"""Star-camera image synthesis: sensor pixels from catalogue star directions.

Ported from the LODESTAR ``moonbench.stars.camera`` module (same author, MIT-relicensed for RILLE).
Stars are rendered with a pixel-integrated Gaussian PSF, Poisson and read noise, dark current,
stray light from the Sun and quantisation, so sub-pixel centroids and photometry stay calibratable.

Every photometric and optical number in ``ST16RT2_LIKE`` is an **assumption** unless marked as
datasheet: only the field of view and the Sun-exclusion angle follow the ST-16RT2 datasheet. The
detector format, aperture, throughput and noise are placeholders that give plausible signal-to-noise,
not a hardware-fidelity claim. Earth glare is not modelled (no Earth direction is supplied).

Conventions:
- Optical frame: x right, y down, z boresight.
- Pixel (u, v) = (column, row). Integer coordinates are pixel **centres**, so the image spans
  [-0.5, W-0.5] x [-0.5, H-0.5].
- ``R_C_I`` is the rotation taking inertial (ICRF) vectors to the optical frame.

The truth sidecar (star IDs and exact projected positions) is private evaluation data. It must never be
handed to the solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


_erf = np.vectorize(math.erf, otypes=[float])  # numpy has no erf; windows are tiny
V0_PHOTONS_S_M2 = (
    1.0e10  # assumed broadband zero point for V = 0 (order of magnitude; declared, not calibrated)
)


@dataclass(frozen=True)
class StarCameraModel:
    name: str
    width_px: int
    height_px: int
    full_fov_deg: float  # across the width
    psf_sigma_px: float
    exposure_s: float
    aperture_diameter_m: float
    throughput_qe: float
    read_noise_e: float
    dark_e_s: float
    sky_background_e_s_px: float
    full_well_e: float
    gain_e_per_dn: float
    bits: int
    sun_exclusion_deg: float
    stray_light_e_s_px_at_exclusion: float
    stray_light_falloff_power: float = 3.0
    assumptions: dict = field(default_factory=dict)

    @property
    def fx(self) -> float:
        return (self.width_px / 2.0) / np.tan(np.radians(self.full_fov_deg) / 2.0)

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return (self.width_px - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height_px - 1) / 2.0

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def electrons_per_s(self, vmag) -> np.ndarray:
        area = np.pi * (self.aperture_diameter_m / 2.0) ** 2
        return (
            V0_PHOTONS_S_M2 * area * self.throughput_qe * 10.0 ** (-0.4 * np.asarray(vmag, float))
        )

    def ray_directions(self) -> np.ndarray:
        """Unit ray (H, W, 3) through every pixel centre, in the optical frame."""
        u = np.arange(self.width_px, dtype=float)
        v = np.arange(self.height_px, dtype=float)
        uu, vv = np.meshgrid(u, v)
        rays = np.stack(
            [(uu - self.cx) / self.fx, (vv - self.cy) / self.fy, np.ones_like(uu)], axis=-1
        )
        return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


ST16RT2_LIKE = StarCameraModel(
    name="st16rt2_like_v0",
    width_px=1024,
    height_px=1024,
    full_fov_deg=16.0,  # datasheet: 8 deg half-angle
    psf_sigma_px=1.0,
    exposure_s=0.1,
    aperture_diameter_m=0.016,
    throughput_qe=0.5,
    read_noise_e=10.0,
    dark_e_s=5.0,
    sky_background_e_s_px=1.0,  # no atmosphere; zodiacal + scattered light placeholder
    full_well_e=10_000.0,
    gain_e_per_dn=2.5,
    bits=12,
    sun_exclusion_deg=34.0,  # datasheet: sun-to-boresight avoidance, short baffle
    stray_light_e_s_px_at_exclusion=2.0e4,  # ~20% of full well per 0.1 s at the datasheet avoidance angle
    assumptions={
        "datasheet": ["full_fov_deg", "sun_exclusion_deg"],
        "placeholder": [
            "width_px",
            "height_px",
            "psf_sigma_px",
            "exposure_s",
            "aperture_diameter_m",
            "throughput_qe",
            "read_noise_e",
            "dark_e_s",
            "sky_background_e_s_px",
            "full_well_e",
            "gain_e_per_dn",
            "bits",
            "stray_light_e_s_px_at_exclusion",
            "stray_light_falloff_power",
            "V0_PHOTONS_S_M2",
        ],
    },
)


def project(camera: StarCameraModel, dirs_C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection of optical-frame directions. Returns (uv (N, 2), in_front (N,))."""
    d = np.atleast_2d(np.asarray(dirs_C, dtype=float))
    in_front = d[:, 2] > 1e-9
    z = np.where(in_front, d[:, 2], 1.0)
    uv = np.column_stack((camera.fx * d[:, 0] / z + camera.cx, camera.fy * d[:, 1] / z + camera.cy))
    return uv, in_front


def mount_from_boresight(boresight_B, right_hint_B=(0.0, -1.0, 0.0)) -> np.ndarray:
    """R_{C<-B} for a camera whose optical z points along ``boresight_B`` and whose x is closest to the hint."""
    z = np.asarray(boresight_B, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(right_hint_B, float)
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("right_hint_B is parallel to the boresight")
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack((x, y, z))  # rows are camera axes in body coordinates


def _psf_window(sigma, u0, v0, half):
    """Pixel-integrated Gaussian weights on a (2h+1)^2 window centred on the nearest pixel."""
    iu, iv = int(np.rint(u0)), int(np.rint(v0))
    cols = np.arange(iu - half, iu + half + 1)
    rows = np.arange(iv - half, iv + half + 1)
    s = np.sqrt(2.0) * sigma
    wu = 0.5 * (_erf((cols + 0.5 - u0) / s) - _erf((cols - 0.5 - u0) / s))
    wv = 0.5 * (_erf((rows + 0.5 - v0) / s) - _erf((rows - 0.5 - v0) / s))
    return rows, cols, np.outer(wv, wu)


@dataclass
class StarFrame:
    image_dn: np.ndarray  # (H, W) uint16, the only thing the solver may see
    exposure_s: float
    camera: str
    status: dict  # public, observable conditions (e.g. a saturated fraction a real tracker reports)
    truth: dict  # PRIVATE: star IDs, exact uv, Sun angle. Never pass to the solver.


def stray_light_e_s(camera: StarCameraModel, angle_deg: float, exclusion_deg: float) -> float:
    """Declared stray-light model: saturating inside the exclusion cone, power-law falloff outside."""
    if angle_deg <= exclusion_deg:
        return camera.full_well_e / camera.exposure_s * 10.0  # blinding
    return (
        camera.stray_light_e_s_px_at_exclusion
        * (exclusion_deg / angle_deg) ** camera.stray_light_falloff_power
    )


def render(
    camera: StarCameraModel,
    stars_I: np.ndarray,
    vmag: np.ndarray,
    number: np.ndarray,
    R_C_I: np.ndarray,
    rng: np.random.Generator,
    *,
    sun_I: np.ndarray | None = None,
    occlusion_mask: np.ndarray | None = None,
    ground_e_s_px: float = 0.0,
    noise: bool = True,
    psf_half_window: int = 4,
) -> StarFrame:
    """Render one star-camera exposure.

    stars_I, vmag, number: catalogue unit directions (N, 3) in the inertial frame, visual magnitudes, ids.
    R_C_I: camera attitude, R_{C<-I}. Simulator truth legitimately drives sensor generation here.
    sun_I: unit Sun direction in the inertial frame (drives stray light). None means no stray light,
        which leaves a nearly empty dark frame: the solver's median/MAD noise estimate then collapses
        (read noise is clipped at zero) and noise pixels swamp detection. Always pass the Sun for a
        frame you intend to solve; ``StarTracker`` does.
    occlusion_mask: (H, W) bool, True where something (rover body, terrain from a depth buffer) blocks the sky.
    ground_e_s_px: radiance of occluding surfaces (sunlit regolith is bright; shadowed is ~0).
    """
    H, W = camera.height_px, camera.width_px
    R_C_I = np.asarray(R_C_I, float)
    stars_C = np.asarray(stars_I, float) @ R_C_I.T
    uv, in_front = project(camera, stars_C)
    margin = psf_half_window + 1
    on_chip = (
        in_front
        & (uv[:, 0] > -margin)
        & (uv[:, 0] < W - 1 + margin)
        & (uv[:, 1] > -margin)
        & (uv[:, 1] < H - 1 + margin)
    )

    # Per-pixel sky visibility (rover body, or terrain from a depth buffer).
    sky_visible = np.ones((H, W), dtype=bool)
    if occlusion_mask is not None:
        if occlusion_mask.shape != (H, W):
            raise ValueError("occlusion_mask must match the image shape")
        sky_visible &= ~occlusion_mask

    # Mean electron image.
    t = camera.exposure_s
    boresight_I = R_C_I.T @ np.array([0.0, 0.0, 1.0])
    sun_angle = None
    stray = 0.0
    if sun_I is not None:
        cos_sun = float(np.clip(boresight_I @ np.asarray(sun_I, float), -1.0, 1.0))
        sun_angle = float(np.degrees(np.arccos(cos_sun)))
        stray = stray_light_e_s(camera, sun_angle, camera.sun_exclusion_deg)
    mean_e = np.full((H, W), (camera.dark_e_s + stray) * t)
    mean_e += np.where(sky_visible, camera.sky_background_e_s_px, ground_e_s_px) * t

    star_signal = camera.electrons_per_s(vmag) * t
    rendered = np.zeros(len(uv), dtype=bool)
    for i in np.flatnonzero(on_chip):
        rows, cols, w = _psf_window(camera.psf_sigma_px, uv[i, 0], uv[i, 1], psf_half_window)
        r_ok = (rows >= 0) & (rows < H)
        c_ok = (cols >= 0) & (cols < W)
        if not (r_ok.any() and c_ok.any()):
            continue
        rr, cc = rows[r_ok], cols[c_ok]
        patch = w[np.ix_(r_ok, c_ok)] * star_signal[i]
        patch = patch * sky_visible[np.ix_(rr, cc)]  # stars behind terrain or rover deliver nothing
        mean_e[np.ix_(rr, cc)] += patch
        rendered[i] = patch.sum() > 0

    if noise:
        electrons = rng.poisson(mean_e).astype(float) + rng.normal(0.0, camera.read_noise_e, (H, W))
    else:
        electrons = mean_e.copy()
    electrons = np.clip(electrons, 0.0, camera.full_well_e)
    dn = np.clip(np.floor(electrons / camera.gain_e_per_dn), 0, 2**camera.bits - 1).astype(
        np.uint16
    )

    saturation_dn = min(2**camera.bits - 1, int(camera.full_well_e // camera.gain_e_per_dn))
    saturated = dn >= saturation_dn  # full well or ADC ceiling, whichever comes first
    in_image = (
        rendered
        & (uv[:, 0] >= -0.5)
        & (uv[:, 0] <= W - 0.5)
        & (uv[:, 1] >= -0.5)
        & (uv[:, 1] <= H - 0.5)
    )
    return StarFrame(
        image_dn=dn,
        exposure_s=t,
        camera=camera.name,
        status={"saturated_fraction": float(saturated.mean())},
        truth={
            "star_numbers": number[in_image],
            "uv": uv[in_image],
            "vmag": vmag[in_image],
            "electrons": star_signal[in_image],
            "sun_boresight_deg": sun_angle,
            "sky_visible_fraction": float(sky_visible.mean()),
            "R_C_I": R_C_I.copy(),
        },
    )
