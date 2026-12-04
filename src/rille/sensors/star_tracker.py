"""Simulated star tracker: lunar inertial frame, exposure gating, rendering, solving, covariance.

Frames and conventions (all rotations are active, ``v_dst = R_dst_src v_src``):

- ``E``  local ENU at the site (east, north, up), the RILLE terrain/world frame.
- ``B``  rover root body frame, the frame ``data.xmat`` of the MuJoCo ``rover`` body rotates.
- ``C``  star camera optical frame: x right, y down, z boresight (``mount_from_boresight``).
- ``I``  ICRF (J2000 axes), the frame the catalogue is expressed in.

Chain: ``v_C = R_C_B R_E_B^T R_I_E^T v_I``. ``R_E_B`` (``R_enu_body``) is supplied by the caller,
``R_C_B`` comes from the spec's boresight, and ``R_I_E`` comes from the simplified lunar
orientation below.

Lunar orientation is the **simplified IAU 2009 model**: pole right ascension 269.9949 deg,
declination 66.5392 deg, prime meridian ``W = 38.3213 deg + 13.17635815 deg/day * d`` with ``d`` the
days from J2000 TDB (TDB is approximated by TT, error <= 2 ms, <= 0.001 arcsec of rotation). No
libration terms, precession or nutation of the pole, and no principal-axis (DE421) offset are
modelled; the real orientation differs by up to a few arcminutes. Stars are rendered and solved
with the same inertial directions, so these simplifications shift the *reported inertial attitude*,
not the solver's relative accuracy. Stellar aberration and the Moon's velocity are not modelled.

Timing: ``t_acq_ns`` is the start of the exposure. The attitude is evaluated for the pose the
caller supplies at that instant, and the rate gate bounds how far the body can turn during the
exposure (``max_rate_rad_s * exposure_s``). ``t_delivery_ns = t_acq_ns + exposure + processing``.

Covariance: the measurement covariance is a **body-frame right tangent**, ``R_I_B_meas =
R_I_B_true exp([theta]x)`` with ``theta ~ N(0, covariance_body_rad2)``, in rad^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from os import PathLike
from pathlib import Path

import numpy as np

from .stars.camera import ST16RT2_LIKE, mount_from_boresight, render
from .stars.catalog import load_bsc5, synthetic_catalog
from .stars.solver import ARCSEC, SolverConfig, StarSolver

REFUSAL_REASONS = (
    "sun_exclusion",
    "horizon_occlusion",
    "rate_gate",
    "too_few_stars",
    "no_solution",
)
POLE_RA_DEG = 269.9949
POLE_DEC_DEG = 66.5392
PRIME_MERIDIAN_DEG = 38.3213
SPIN_DEG_PER_DAY = 13.17635815
TT_MINUS_UTC_S = 37.0 + 32.184  # valid from 2017-01-01 (the last leap second to date)
_J2000_TT = datetime(2000, 1, 1, 12, 0, 0)


# ------------------------------------------------------------------------------ lunar frame
def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _parse_epoch(epoch_utc: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        raise ValueError(f"epoch_utc must be an ISO-8601 UTC string, got {epoch_utc!r}") from None
    if parsed.tzinfo is not None:
        if parsed.utcoffset() != timedelta(0):
            raise ValueError("epoch_utc must be in UTC")
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    if parsed < datetime(2017, 1, 1):
        raise ValueError("epoch_utc before 2017-01-01 is unsupported (fixed 37 s TAI-UTC)")
    return parsed


def moon_fixed_to_icrf(epoch_utc: str, t_ns: int = 0) -> np.ndarray:
    """R_ICRF<-fixed for the simplified IAU 2009 lunar orientation at ``epoch_utc + t_ns``."""
    when = _parse_epoch(epoch_utc) + timedelta(microseconds=t_ns / 1000.0)
    days = ((when - _J2000_TT).total_seconds() + TT_MINUS_UTC_S) / 86400.0
    w = math.radians(PRIME_MERIDIAN_DEG + SPIN_DEG_PER_DAY * days)
    ra, dec = math.radians(POLE_RA_DEG), math.radians(POLE_DEC_DEG)
    return _rz(ra + math.pi / 2) @ _rx(math.pi / 2 - dec) @ _rz(w)


def enu_to_fixed(lat_deg: float, lon_deg: float) -> np.ndarray:
    """R_fixed<-ENU at a selenographic site (columns are east, north, up in the lunar-fixed frame)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    east = [-math.sin(lon), math.cos(lon), 0.0]
    north = [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    up = [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    return np.column_stack((east, north, up))


def icrf_from_enu(site: dict, epoch_utc: str, t_ns: int = 0) -> np.ndarray:
    """R_I_E: local ENU at ``site`` to ICRF at ``epoch_utc + t_ns`` (simplified, see module doc)."""
    return moon_fixed_to_icrf(epoch_utc, t_ns) @ enu_to_fixed(site["lat_deg"], site["lon_deg"])


def _check_site(site) -> dict:
    if not isinstance(site, dict) or set(site) != {"lat_deg", "lon_deg"}:
        raise ValueError("site must be {'lat_deg': ..., 'lon_deg': ...} in selenographic degrees")
    lat, lon = site["lat_deg"], site["lon_deg"]
    ok = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lat, lon))
    if not ok or abs(lat) > 90:
        raise ValueError("site latitude must be within [-90, 90] and longitude finite")
    return {"lat_deg": float(lat), "lon_deg": float(lon)}


# ------------------------------------------------------------------------------ spec and outputs
@dataclass(frozen=True)
class StarTrackerSpec:
    """Star tracker geometry, gating, timing and accuracy.

    fov_deg:           full field of view across the image width (deg). 16 matches the ST-16RT2;
                       the 80-star synthetic catalogue needs a wide field (default 40).
    resolution_px:     (width, height) of the detector.
    boresight_B:       optical axis in the body frame (default zenith for a level rover).
    right_hint_B:      body direction closest to the camera x axis (disambiguates roll about boresight).
    sun_exclusion_deg: refuse when the boresight is within this half-angle of the Sun.
    max_rate_rad_s:    quiet gate on |omega| during the exposure.
    exposure_s, rate_hz, processing_s: timing. ``exposure_s <= 1/rate_hz``.
    sigma_cross_arcsec, sigma_roll_arcsec: spec 1-sigma about the camera x/y axes and about the boresight.
    covariance_floor:  "spec" (default) inflates the solver covariance so it is never below the spec
                       covariance; "solver" reports the solver covariance unchanged. The solver's own
                       covariance is optimistic by 2-3.5x on real skies.
    catalog:           "synthetic" (authored 80-star fixture, anchored over the zenith at the epoch)
                       or a path to a BSC5 binary (ICRF, proper motion applied to the epoch).
    catalog_sha256:    optional expected SHA-256 of a BSC5 file.
    limiting_vmag:     faintest catalogue magnitude given to the solver.
    seed:              integer seed of the per-exposure noise.
    """

    fov_deg: float = 40.0
    resolution_px: tuple = (1024, 1024)
    boresight_B: tuple = (0.0, 0.0, 1.0)
    right_hint_B: tuple = (0.0, -1.0, 0.0)
    sun_exclusion_deg: float = 34.0
    max_rate_rad_s: float = 2.0e-3
    exposure_s: float = 0.1
    rate_hz: float = 1.0
    processing_s: float = 0.05
    sigma_cross_arcsec: float = 5.0
    sigma_roll_arcsec: float = 55.0
    covariance_floor: str = "spec"
    catalog: str | PathLike = "synthetic"
    catalog_sha256: str | None = None
    limiting_vmag: float = 6.0
    seed: int = 0

    def __post_init__(self):
        def positive(name, value, upper=math.inf):
            if not (isinstance(value, (int, float)) and math.isfinite(value) and 0 < value < upper):
                raise ValueError(f"StarTrackerSpec.{name} must be finite and in (0, {upper})")

        positive("fov_deg", self.fov_deg, 180.0)
        positive("sun_exclusion_deg", self.sun_exclusion_deg, 180.0)
        positive("max_rate_rad_s", self.max_rate_rad_s)
        positive("exposure_s", self.exposure_s)
        positive("rate_hz", self.rate_hz)
        positive("sigma_cross_arcsec", self.sigma_cross_arcsec)
        positive("sigma_roll_arcsec", self.sigma_roll_arcsec)
        if not (isinstance(self.processing_s, (int, float)) and self.processing_s >= 0):
            raise ValueError("StarTrackerSpec.processing_s must be non-negative")
        if self.exposure_s > 1.0 / self.rate_hz:
            raise ValueError("StarTrackerSpec.exposure_s cannot exceed the frame period 1/rate_hz")
        if (
            len(self.resolution_px) != 2
            or not all(type(n) is int and 16 <= n <= 8192 for n in self.resolution_px)
        ):
            raise ValueError("StarTrackerSpec.resolution_px must be two integers in [16, 8192]")
        if self.covariance_floor not in ("spec", "solver"):
            raise ValueError("StarTrackerSpec.covariance_floor must be 'spec' or 'solver'")
        for name in ("boresight_B", "right_hint_B"):
            v = np.asarray(getattr(self, name), dtype=float)
            if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) == 0:
                raise ValueError(f"StarTrackerSpec.{name} must be a finite nonzero 3-vector")
        mount_from_boresight(self.boresight_B, self.right_hint_B)  # raises if parallel
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("StarTrackerSpec.seed must be a non-negative integer")
        if not isinstance(self.limiting_vmag, (int, float)) or not math.isfinite(self.limiting_vmag):
            raise ValueError("StarTrackerSpec.limiting_vmag must be finite")


@dataclass(frozen=True)
class AttitudeMeasurement:
    """A solved attitude. Times are integer simulation nanoseconds."""

    t_acq_ns: int  # exposure start
    t_delivery_ns: int  # t_acq + exposure + processing
    quaternion_icrf_from_body_wxyz: np.ndarray  # R_I_B, active Hamilton, unit
    covariance_body_rad2: np.ndarray  # 3x3, body-frame right tangent, rad^2 (floor applied)
    n_matched: int
    residual_rms_arcsec: float


@dataclass(frozen=True)
class Refusal:
    """The tracker declined to produce an attitude. ``reason`` is one of ``REFUSAL_REASONS``."""

    t_acq_ns: int
    reason: str
    detail: str = ""


# ------------------------------------------------------------------------------ helpers
def quaternion_wxyz(R) -> np.ndarray:
    """Active Hamilton unit quaternion (w >= 0) of a proper rotation matrix (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = np.array([s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        v = np.zeros(3)
        v[i] = s / 4
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = np.array([(R[k, j] - R[j, k]) / s, *v])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quaternion_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def apply_covariance_floor(solver_cov: np.ndarray, floor_cov: np.ndarray) -> np.ndarray:
    """Smallest covariance >= both ``solver_cov`` and ``floor_cov`` in the Loewner order sense.

    Whitens with the floor (``floor = L L^T``), raises every eigenvalue of the whitened solver
    covariance to at least 1, and unwhitens. If ``solver_cov >= floor_cov`` it is returned unchanged;
    the result minus ``floor_cov`` is always positive semi-definite.
    """
    L = np.linalg.cholesky(floor_cov)
    Linv = np.linalg.inv(L)
    whitened = Linv @ solver_cov @ Linv.T
    values, vectors = np.linalg.eigh(0.5 * (whitened + whitened.T))
    raised = (vectors * np.maximum(values, 1.0)) @ vectors.T
    out = L @ raised @ L.T
    return 0.5 * (out + out.T)


class TerrainHorizon:
    """Terrain occlusion on a bundle's height grid via ``companion.trace_heightfield``.

    ``TerrainHorizon(bundle).at(position_enu_m)`` returns a ``horizon_fn(direction_enu) -> bool``
    that is True when a ray from that ENU position (same frame as the bundle) hits the terrain.
    Rays that leave the finite tile without a hit are treated as clear sky.
    """

    def __init__(self, bundle):
        from .. import companion

        spacing = float(bundle.east_m[1] - bundle.east_m[0])
        if not (
            math.isclose(spacing, companion.SPACING, abs_tol=1e-9)
            and math.isclose(float(bundle.north_m[1] - bundle.north_m[0]), spacing, abs_tol=1e-9)
        ):
            raise ValueError(f"TerrainHorizon needs a {companion.SPACING} m height grid")
        self._trace = companion.trace_heightfield
        self._origin = np.array([bundle.east_m[0], bundle.north_m[0], 0.0])
        self._heights = tuple(tuple(map(float, row)) for row in bundle.up_m)

    def at(self, position_enu_m):
        origin = tuple(np.asarray(position_enu_m, dtype=float) - self._origin)

        def occluded(direction_enu) -> bool:
            d = np.asarray(direction_enu, dtype=float)
            return self._trace(self._heights, origin, tuple(d / np.linalg.norm(d))) is not None

        return occluded


# ------------------------------------------------------------------------------ the sensor
class StarTracker:
    """Render a star frame at the supplied attitude and solve it, or refuse with a reason."""

    def __init__(self, spec: StarTrackerSpec, site: dict, epoch_utc: str):
        self.spec = spec
        self.site = _check_site(site)
        _parse_epoch(epoch_utc)
        self.epoch_utc = epoch_utc
        width, height = spec.resolution_px
        self.camera = replace(
            ST16RT2_LIKE,
            name="rille_star_tracker",
            width_px=width,
            height_px=height,
            full_fov_deg=spec.fov_deg,
            exposure_s=spec.exposure_s,
            sun_exclusion_deg=spec.sun_exclusion_deg,
        )
        if spec.catalog == "synthetic":
            if spec.catalog_sha256 is not None:
                raise ValueError("catalog_sha256 only applies to a BSC5 path")
            catalog = synthetic_catalog()
        else:
            catalog = load_bsc5(Path(spec.catalog), spec.catalog_sha256)
        self.catalog = catalog
        stars = catalog.directions_at(_years_since_j2000(epoch_utc))
        if spec.catalog == "synthetic":  # authored in ENU: freeze into ICRF at the epoch
            stars = stars @ icrf_from_enu(self.site, epoch_utc, 0).T
        self._stars_I = stars
        self.solver = StarSolver(
            self.camera,
            self._stars_I,
            catalog.vmag,
            SolverConfig(limiting_vmag=spec.limiting_vmag),
        )
        self.R_C_B = mount_from_boresight(spec.boresight_B, spec.right_hint_B)
        self._floor_C = np.diag(
            [
                (spec.sigma_cross_arcsec * ARCSEC) ** 2,
                (spec.sigma_cross_arcsec * ARCSEC) ** 2,
                (spec.sigma_roll_arcsec * ARCSEC) ** 2,
            ]
        )
        ex, ey = (self.camera.width_px - 0.5, self.camera.height_px - 0.5)
        corners = np.array([[-0.5, -0.5], [ex, -0.5], [ex, ey], [-0.5, ey]])
        rays = np.column_stack(
            ((corners[:, 0] - self.camera.cx) / self.camera.fx,
             (corners[:, 1] - self.camera.cy) / self.camera.fy,
             np.ones(4))
        )
        # Boresight first, then the four image corners (optical frame, unit).
        self._rays_C = np.vstack(([0.0, 0.0, 1.0], rays / np.linalg.norm(rays, axis=1, keepdims=True)))

    def observe(self, t_ns, R_enu_body, omega_B, sun_dir_enu, horizon_fn=None):
        """Attempt one exposure starting at ``t_ns`` (integer ns since the simulation epoch).

        R_enu_body: R_E_B, body to ENU rotation (3x3), at ``t_ns``.
        omega_B:    body angular rate, rad/s (only its norm is used, for the quiet gate).
        sun_dir_enu: unit vector toward the Sun in ENU.
        horizon_fn: ``direction_enu -> bool`` (True = occluded), checked at the boresight and the
                    four image corners. None checks only the geometric (flat) horizon.

        Returns ``AttitudeMeasurement`` or ``Refusal``. Checks run in this order: rate gate, Sun
        exclusion, horizon, then render and solve.
        """
        if type(t_ns) is not int:
            raise ValueError("t_ns must be an integer number of nanoseconds")
        R_E_B = np.asarray(R_enu_body, dtype=float)
        if R_E_B.shape != (3, 3) or not (
            np.isfinite(R_E_B).all()
            and np.allclose(R_E_B @ R_E_B.T, np.eye(3), atol=1e-6)
            and np.linalg.det(R_E_B) > 0
        ):
            raise ValueError("R_enu_body must be a proper rotation matrix")
        omega = np.asarray(omega_B, dtype=float)
        sun_E = np.asarray(sun_dir_enu, dtype=float)
        if omega.shape != (3,) or sun_E.shape != (3,) or not (
            np.isfinite(omega).all() and np.isfinite(sun_E).all() and np.linalg.norm(sun_E) > 0
        ):
            raise ValueError("omega_B and sun_dir_enu must be finite 3-vectors (Sun nonzero)")
        sun_E = sun_E / np.linalg.norm(sun_E)
        spec = self.spec

        rate = float(np.linalg.norm(omega))
        if rate > spec.max_rate_rad_s:
            return Refusal(t_ns, "rate_gate", f"|omega|={rate:.3e} rad/s")
        rays_E = self._rays_C @ self.R_C_B @ R_E_B.T  # rows: C->B->E for each ray
        sun_angle = math.degrees(math.acos(float(np.clip(rays_E[0] @ sun_E, -1, 1))))
        if sun_angle < spec.sun_exclusion_deg:
            return Refusal(t_ns, "sun_exclusion", f"boresight-Sun angle {sun_angle:.2f} deg")
        if horizon_fn is None:
            blocked = bool((rays_E[:, 2] <= 0.0).any())
        else:
            blocked = any(bool(horizon_fn(r)) for r in rays_E)
        if blocked:
            return Refusal(t_ns, "horizon_occlusion", "boresight or image corner below the horizon")

        R_I_E = icrf_from_enu(self.site, self.epoch_utc, t_ns)
        R_C_I = self.R_C_B @ R_E_B.T @ R_I_E.T
        rng = np.random.default_rng([spec.seed, t_ns])
        frame = render(
            self.camera,
            self._stars_I,
            self.catalog.vmag,
            self.catalog.number,
            R_C_I,
            rng,
            sun_I=R_I_E @ sun_E,
        )
        solution = self.solver.solve(frame.image_dn)
        if not solution.valid:
            reason = "too_few_stars" if solution.reason in ("blank", "too_few_stars") else "no_solution"
            return Refusal(t_ns, reason, f"solver: {solution.reason}")

        # Camera-frame covariance (R_est = exp([e_C]x) R_true) -> body right tangent.
        cov_C = solution.covariance_rad2
        if spec.covariance_floor == "spec":
            cov_C = apply_covariance_floor(cov_C, self._floor_C)
        cov_B = self.R_C_B.T @ cov_C @ self.R_C_B
        R_I_B = solution.R_C_I.T @ self.R_C_B
        exposure_ns = round(spec.exposure_s * 1e9)
        return AttitudeMeasurement(
            t_acq_ns=t_ns,
            t_delivery_ns=t_ns + exposure_ns + round(spec.processing_s * 1e9),
            quaternion_icrf_from_body_wxyz=quaternion_wxyz(R_I_B),
            covariance_body_rad2=0.5 * (cov_B + cov_B.T),
            n_matched=solution.n_matched,
            residual_rms_arcsec=float(solution.residual_rms_arcsec),
        )

    def true_icrf_from_body(self, t_ns, R_enu_body) -> np.ndarray:
        """R_I_B implied by the truth pose (for evaluation; not available to a real estimator)."""
        return icrf_from_enu(self.site, self.epoch_utc, t_ns) @ np.asarray(R_enu_body, dtype=float)


def _years_since_j2000(epoch_utc: str) -> float:
    return ((_parse_epoch(epoch_utc) - _J2000_TT).total_seconds() + TT_MINUS_UTC_S) / (
        365.25 * 86400.0
    )
