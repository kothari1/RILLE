"""Image-only star-tracker attitude solver (ported from LODESTAR ``moonbench.stars.solver``).

Inputs are limited to what a real tracker has: the image, its calibration (``StarCameraModel``) and a star
catalog of directions at the observation epoch. The solver never sees true attitude or star identities. The
renderer's truth sidecar is used only by evaluators.

Pipeline:
1. ``detect``: robust background (median/MAD), threshold, 8-connected components and intensity-weighted
   sub-pixel centroids. Components touching saturation are flagged.
2. Lost-in-space identification: inter-star angles of the brightest detections are matched against a
   catalog pair table (sorted angles + ``searchsorted``) to find consistent triangles.
3. Verification: each triangle hypothesis gives an attitude (SVD/Kabsch). It is accepted only if enough of
   the other detections land on catalog stars. A second, different verified attitude means ``ambiguous``.
4. Refinement: SVD (equivalent to QUEST/Davenport) over all matched stars. The covariance is
   sigma^2 (sum (I - b b^T))^-1, a small-angle model. It is known to be optimistic on real skies
   (2-3.5x), which is why ``StarTrackerSpec`` applies a spec covariance floor by default.

Every outcome has an explicit reason: ``ok`` or one of ``NO_FIX_REASONS``.

Not tetra3/cedar-solve: this module is dependency-free (numpy only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .camera import StarCameraModel

ARCSEC = np.pi / (180 * 3600)
NO_FIX_REASONS = ("blank", "stray_light", "saturated", "too_few_stars", "no_match", "ambiguous")


@dataclass(frozen=True)
class SolverConfig:
    threshold_sigma: float = 5.0
    min_pixels: int = 2
    max_detections: int = 40
    brightest_for_id: int = 8
    angle_tolerance_rad: float = 60 * ARCSEC
    match_radius_px: float = 2.0
    min_verified: int = 5
    min_verified_fraction: float = 0.5
    max_saturated_fraction: float = 0.2
    limiting_vmag: float = 6.0
    max_hypotheses: int = 20000
    ambiguity_probe: int = (
        200  # hypotheses examined after the first verified one, to catch a rival attitude
    )
    min_matched: int = 4  # a lone triangle verifies itself; demand at least one independent star
    stray_light_background_fraction: float = (
        0.05  # of full well above the calibrated dark + sky level
    )
    centroid_floor_px: float = (
        0.02  # per-axis centroid 1-sigma floor (PSF model / pixel-response limits)
    )
    # sigma_c ~ sqrt(2) psf_sigma / SNR per axis for a background-limited Gaussian PSF (first principles, not tuned).
    centroid_noise_factor: float = 1.4142


@dataclass
class Detection:
    uv: np.ndarray  # (N, 2) centroids, brightest first
    flux_dn: np.ndarray
    saturated: np.ndarray
    npix: np.ndarray
    background_dn: float
    noise_dn: float


@dataclass
class Solution:
    valid: bool
    reason: str
    R_C_I: np.ndarray | None = None  # camera attitude, R_{C<-I}
    covariance_rad2: np.ndarray | None = None  # 3x3, small-angle rotation error in the camera frame
    n_detected: int = 0
    n_matched: int = 0
    residual_rms_arcsec: float | None = None
    matched_catalog_index: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------- detection
def detect(
    image_dn: np.ndarray, camera: StarCameraModel, cfg: SolverConfig = SolverConfig()
) -> Detection:
    img = np.asarray(image_dn, dtype=float)
    background = float(np.median(img))
    noise = float(1.4826 * np.median(np.abs(img - background))) or 1.0
    saturation_dn = min(2**camera.bits - 1, int(camera.full_well_e // camera.gain_e_per_dn))
    mask = img > background + cfg.threshold_sigma * noise
    H, W = img.shape
    seen = np.zeros_like(mask)
    centroids, fluxes, sat, npix = [], [], [], []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        queue, pixels = deque([start]), []
        seen[start] = True
        while queue:
            r, c = queue.popleft()
            pixels.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        queue.append((rr, cc))
        if len(pixels) < cfg.min_pixels:
            continue
        rows, cols = np.array(pixels).T
        # Grow by one pixel so the PSF wings contribute to the centroid.
        r0, r1 = max(rows.min() - 1, 0), min(rows.max() + 2, H)
        c0, c1 = max(cols.min() - 1, 0), min(cols.max() + 2, W)
        # Unclipped: clipping negative noise to zero biases centroids toward the window centre.
        patch = img[r0:r1, c0:c1] - background
        total = patch.sum()
        if total <= 0:
            continue
        rr, cc = np.mgrid[r0:r1, c0:c1]
        centroids.append(((patch * cc).sum() / total, (patch * rr).sum() / total))
        fluxes.append(total)
        npix.append(patch.size)
        sat.append(bool((img[rows, cols] >= saturation_dn).any()))
    order = np.argsort(fluxes)[::-1][: cfg.max_detections]
    uv = np.array(centroids, dtype=float).reshape(-1, 2)[order]
    return Detection(
        uv=uv,
        flux_dn=np.asarray(fluxes, float)[order],
        saturated=np.asarray(sat, bool)[order],
        npix=np.asarray(npix, int)[order],
        background_dn=background,
        noise_dn=noise,
    )


def unproject(camera: StarCameraModel, uv: np.ndarray) -> np.ndarray:
    uv = np.atleast_2d(uv)
    d = np.column_stack(
        ((uv[:, 0] - camera.cx) / camera.fx, (uv[:, 1] - camera.cy) / camera.fy, np.ones(len(uv)))
    )
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------------- catalog index
class PairIndex:
    """All catalog star pairs closer than the field diagonal, sorted by angle."""

    def __init__(self, directions_I: np.ndarray, max_angle_rad: float):
        self.dirs = np.asarray(directions_I, float)
        cos_max = np.cos(max_angle_rad)
        i_all, j_all, a_all = [], [], []
        for i in range(len(self.dirs) - 1):
            dots = self.dirs[i + 1 :] @ self.dirs[i]
            close = np.flatnonzero(dots > cos_max)
            if close.size:
                i_all.append(np.full(close.size, i))
                j_all.append(close + i + 1)
                a_all.append(np.arccos(np.clip(dots[close], -1, 1)))
        i_all = np.concatenate(i_all) if i_all else np.zeros(0, int)
        j_all = np.concatenate(j_all) if j_all else np.zeros(0, int)
        a_all = np.concatenate(a_all) if a_all else np.zeros(0)
        order = np.argsort(a_all)
        self.i, self.j, self.angle = i_all[order], j_all[order], a_all[order]
        # Per-star neighbour lists (both directions) for the third-vertex lookup.
        both_i = np.concatenate((self.i, self.j))
        both_j = np.concatenate((self.j, self.i))
        both_a = np.concatenate((self.angle, self.angle))
        by_star = np.argsort(both_i, kind="stable")
        sorted_i, sorted_j, sorted_a = both_i[by_star], both_j[by_star], both_a[by_star]
        starts = np.searchsorted(sorted_i, np.arange(len(self.dirs) + 1))
        self._nbr = [sorted_j[starts[k] : starts[k + 1]] for k in range(len(self.dirs))]
        self._nbr_ang = [sorted_a[starts[k] : starts[k + 1]] for k in range(len(self.dirs))]

    def neighbours_at(self, star: int, angle: float, tol: float) -> np.ndarray:
        return self._nbr[star][np.abs(self._nbr_ang[star] - angle) < tol]

    def pairs_near(self, angle: float, tol: float):
        lo, hi = np.searchsorted(self.angle, [angle - tol, angle + tol])
        return self.i[lo:hi], self.j[lo:hi]


def _kabsch(b_C: np.ndarray, r_I: np.ndarray, weights=None) -> np.ndarray:
    """R_{C<-I} minimising sum w |b - R r|^2 (SVD solution of Wahba's problem, equivalent to QUEST/Davenport)."""
    w = np.ones(len(b_C)) if weights is None else np.asarray(weights, float)
    B = (b_C * w[:, None]).T @ r_I
    U, _, Vt = np.linalg.svd(B)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


class StarSolver:
    def __init__(
        self,
        camera: StarCameraModel,
        catalog_dirs_I: np.ndarray,
        catalog_vmag: np.ndarray,
        cfg=SolverConfig(),
    ):
        keep = np.asarray(catalog_vmag) <= cfg.limiting_vmag
        self.camera, self.cfg = camera, cfg
        self.catalog_index = np.flatnonzero(keep)
        self.dirs = np.asarray(catalog_dirs_I, float)[keep]
        half_diag = np.arctan(np.hypot(camera.width_px, camera.height_px) / 2 / camera.fx)
        self.half_diag = half_diag
        self.pairs = PairIndex(self.dirs, 2 * half_diag)

    # -------------------------------------------------------------------------------- hypotheses
    def _triangle_hypotheses(self, b: np.ndarray):
        cfg, n = self.cfg, min(len(b), self.cfg.brightest_for_id)
        tol = cfg.angle_tolerance_rad
        for a in range(n):
            for c in range(a + 1, n):
                for e in range(c + 1, n):
                    ang_ac = np.arccos(np.clip(b[a] @ b[c], -1, 1))
                    ang_ae = np.arccos(np.clip(b[a] @ b[e], -1, 1))
                    ang_ce = np.arccos(np.clip(b[c] @ b[e], -1, 1))
                    pi, pj = self.pairs.pairs_near(ang_ac, tol)
                    if pi.size == 0:
                        continue
                    for s, t in ((pi, pj), (pj, pi)):  # either catalog star can be detection a
                        for x, y in zip(s, t):
                            zs = np.intersect1d(
                                self.pairs.neighbours_at(x, ang_ae, tol),
                                self.pairs.neighbours_at(y, ang_ce, tol),
                            )
                            for z in zs:
                                if z in (x, y):
                                    continue
                                # Handedness: the detected and catalog triangles must have the same orientation.
                                if np.sign(np.linalg.det(np.vstack((b[a], b[c], b[e])))) != np.sign(
                                    np.linalg.det(
                                        np.vstack((self.dirs[x], self.dirs[y], self.dirs[z]))
                                    )
                                ):
                                    continue
                                yield (a, c, e), (x, y, z)

    def _verify(self, R_C_I: np.ndarray, uv: np.ndarray):
        """Match every detection to the nearest predicted catalog star within the match radius."""
        boresight_I = R_C_I[2]
        near = np.flatnonzero(self.dirs @ boresight_I > np.cos(self.half_diag * 1.05))
        pred_C = self.dirs[near] @ R_C_I.T
        front = pred_C[:, 2] > 0
        near, pred_C = near[front], pred_C[front]
        pred_uv = np.column_stack(
            (
                self.camera.fx * pred_C[:, 0] / pred_C[:, 2] + self.camera.cx,
                self.camera.fy * pred_C[:, 1] / pred_C[:, 2] + self.camera.cy,
            )
        )
        matches = {}
        for k, p in enumerate(uv):
            if len(pred_uv) == 0:
                break
            dist = np.linalg.norm(pred_uv - p, axis=1)
            m = int(np.argmin(dist))
            if dist[m] <= self.cfg.match_radius_px:
                matches[k] = int(near[m])
        return matches

    # -------------------------------------------------------------------------------- solve
    def solve(self, image_dn: np.ndarray) -> Solution:
        cfg = self.cfg
        det = detect(image_dn, self.camera, cfg)
        saturation_dn = min(
            2**self.camera.bits - 1, int(self.camera.full_well_e // self.camera.gain_e_per_dn)
        )
        saturated_fraction = float((np.asarray(image_dn) >= saturation_dn).mean())
        n = len(det.uv)
        diag = {
            "saturated_fraction": saturated_fraction,
            "background_dn": det.background_dn,
            "noise_dn": det.noise_dn,
        }
        if saturated_fraction > cfg.max_saturated_fraction:
            return Solution(False, "saturated", n_detected=n, diagnostics=diag)
        usable = ~det.saturated
        uv = det.uv[usable]
        n_use = len(uv)
        cam = self.camera
        dark_sky_dn = (
            (cam.dark_e_s + cam.sky_background_e_s_px) * cam.exposure_s / cam.gain_e_per_dn
        )
        excess_dn = det.background_dn - dark_sky_dn
        diag["background_excess_dn"] = excess_dn
        washed_out = (
            excess_dn > cfg.stray_light_background_fraction * cam.full_well_e / cam.gain_e_per_dn
        )
        if n_use < cfg.min_matched:
            if washed_out:
                return Solution(False, "stray_light", n_detected=n, diagnostics=diag)
            if n == 0:
                return Solution(False, "blank", diagnostics=diag)
            return Solution(False, "too_few_stars", n_detected=n, diagnostics=diag)
        # Per-star centroid 1-sigma (px) from its signal-to-noise: shot noise of the star plus background noise.
        flux = det.flux_dn[usable]
        var_dn = flux / cam.gain_e_per_dn + det.npix[usable] * det.noise_dn**2
        snr = flux / np.sqrt(var_dn)
        sigma_px = np.hypot(
            cfg.centroid_floor_px, cfg.centroid_noise_factor * cam.psf_sigma_px / snr
        )
        b = unproject(self.camera, uv)
        need = max(
            min(cfg.min_verified, n_use),
            int(np.ceil(cfg.min_verified_fraction * min(n_use, cfg.max_detections))),
        )
        need = max(need, cfg.min_matched)
        best, rivals, tried, after_best = None, [], 0, 0
        for (a, c, e), (x, y, z) in self._triangle_hypotheses(b):
            tried += 1
            if best is not None:
                after_best += 1
                if after_best > cfg.ambiguity_probe:
                    break
            R = _kabsch(b[[a, c, e]], self.dirs[[x, y, z]])
            matches = self._verify(R, uv)
            if len(matches) < need:
                continue
            if best is None or len(matches) > len(best[1]):
                if best is not None:
                    rivals.append(best)
                best = (R, matches)
            else:
                rivals.append((R, matches))
            if tried > cfg.max_hypotheses:
                break
        diag["hypotheses_tried"] = tried
        if best is None:
            return Solution(False, "no_match", n_detected=n, diagnostics=diag)
        R, matches = best
        # Ambiguity: another verified attitude that differs by more than 10 match radii.
        tol_rad = 10 * cfg.match_radius_px / self.camera.fx
        for R2, m2 in rivals:
            dR = R2 @ R.T
            angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            if angle > tol_rad and len(m2) >= 0.8 * len(matches):
                return Solution(
                    False, "ambiguous", n_detected=n, n_matched=len(matches), diagnostics=diag
                )
        # Refine on all matches (two passes: re-match after the first refinement).
        for _ in range(2):
            k = np.array(sorted(matches))
            R = _kabsch(b[k], self.dirs[[matches[i] for i in k]], 1.0 / sigma_px[k] ** 2)
            matches = self._verify(R, uv)
        k = np.array(sorted(matches))
        cat = np.array([matches[i] for i in k])
        pred = self.dirs[cat] @ R.T
        resid = np.arccos(np.clip(np.sum(pred * b[k], axis=1), -1, 1))
        if len(k) < cfg.min_matched:
            return Solution(
                False, "too_few_stars", n_detected=n, n_matched=len(k), diagnostics=diag
            )
        sigma_rad = sigma_px[k] / cam.fx
        info = sum((np.eye(3) - np.outer(v, v)) / s**2 for v, s in zip(b[k], sigma_rad))
        return Solution(
            valid=True,
            reason="ok",
            R_C_I=R,
            covariance_rad2=np.linalg.inv(info),
            n_detected=n,
            n_matched=len(k),
            residual_rms_arcsec=float(np.sqrt(np.mean(resid**2)) / ARCSEC),
            matched_catalog_index=self.catalog_index[cat],
            diagnostics=diag,
        )


def attitude_error_arcsec(R_est: np.ndarray, R_true: np.ndarray) -> float:
    dR = R_est @ R_true.T
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) * 3600)


def attitude_error_vector(R_est: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    """Small-angle error (rad) in the camera frame: R_est = exp([e]x) R_true."""
    dR = R_est @ R_true.T
    return 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
