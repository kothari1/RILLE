"""Opt-in wheel-soil traction for the portable MuJoCo rover (CPU, v1).

With a :class:`SoilSpec`, MuJoCo supplies only the wheel-terrain *normal* force
(wheel geoms get ``condim="1"`` and win the contact through ``priority``). Every
physics step, :class:`SoilModel` reads the per-wheel normal load, contact point
and normal, hub velocity and wheel spin, and applies a terramechanics force at the
contact point through ``data.xfrc_applied``:

* longitudinal traction from the Janosi-Hanamoto shear-stress/shear-displacement
  law integrated over a rigid-wheel contact patch (Wong-Reece style),
* lateral force from the same law with slip angle in place of slip ratio,
* a combined friction-ellipse cap at the Mohr-Coulomb limit ``A*c + N*tan(phi)``,
* compaction (rolling) resistance from Bekker's rigid-wheel sinkage.

Slope dependence is not added by hand: the normal load MuJoCo reports already
carries ``cos(slope)`` and load transfer, and the gravity component along the
slope is resisted only by the soil force.

Forces use the state, contacts and constraint forces of the *previous* step
(``mj_step`` leaves positions, ``cvel`` and ``efc_force`` evaluated at the start
of the step it just took), so the coupling is explicit with a one-step lag of
2.5 ms. A slip-velocity floor keeps the explicit scheme stable at low speed;
the price is slow creep instead of true static holding on slopes (see
``docs/soil.md``).

Sources
-------
* Bekker, M. G. (1969). *Introduction to Terrain-Vehicle Systems*. U. Michigan
  Press. Pressure-sinkage law and rigid-wheel sinkage/compaction resistance.
* Janosi, Z., Hanamoto, B. (1961). The analytical determination of drawbar pull
  as a function of slip for tracked vehicles in deformable soils. Proc. 1st ISTVS.
* Wong, J. Y., Reece, A. R. (1967). Prediction of rigid wheel performance based on
  the analysis of soil-wheel stresses. J. Terramechanics 4(1).
* Carrier, W. D., Olhoeft, G. R., Mendell, W. (1991). Physical properties of the
  lunar surface, ch. 9 in *Lunar Sourcebook*, Cambridge U. Press. Table 9.14
  (p. 529), "Trafficability soil parameters (after Costes et al., 1972; Mitchell
  et al., 1973a, 1974)": n = 1, k_c = 0.14 N/cm^2 (1.4 kN/m^2), k_phi = 0.82 N/cm^3
  (820 kN/m^3), c_b = 0.017 N/cm^2 (0.17 kPa), phi_b = 35 deg, K = 1.8 cm. This is
  the default below. Table 9.12 (p. 510) gives recommended in-situ cohesion and
  friction angle by depth (intercrater): 0-15 cm c = 0.52 kPa (0.44-0.62),
  phi = 42 deg (41-43). Table 9.13 (p. 526): LRV wheel slip 2-3 %.
* Costes, N. C., Farmer, J. E., George, E. B. (1972). Mobility performance of the
  Lunar Roving Vehicle: terrestrial studies - Apollo 15 results. NASA TR R-401.
  LRV design ranges: c_b 0-0.035 N/cm^2, phi_b 35 +/- 4 deg, K 1.78 +/- 0.76 cm,
  n = 1, k_c 0-0.28 N/cm^2, k_phi 0.82 N/cm^3 (as summarised by Carrier 2006).
* Carrier, W. D. (2006). Lunar soil simulation and trafficability parameters.
  Lunar Geotechnical Institute, LPI-hosted report, sections 1-2: the Boeing LRV
  soil types A, A1, B, C, C1 built from those ranges; B (= Table 9.14) was judged
  the best match to Apollo 15 LRV performance.
* Wong, J. Y. (2008). *Theory of Ground Vehicles*, 4th ed., Wiley. Commonly cited
  for the same lunar-soil row; not re-checked against the book.
* Ishigami, G. et al. (2007). Terramechanics-based model for steering maneuver of
  planetary exploration rovers on loose soil. J. Field Robotics 24(3). Lateral
  shear from slip angle.

Assumptions (not measured for any particular rover or site): shear deformation
modulus K = 1.8 cm is the Table 9.14 value (Costes et al. give 1.78 cm; the
Sourcebook footnotes a units-conversion error in Mitchell et al.); the lateral
modulus K_y defaults to K; the lateral shear displacement is taken as
``x * tan(beta)`` along the patch (no slip coupling); the shear strength in the
lateral direction uses the same c and phi; contact length is the chord of the
Bekker sinkage ``sqrt(2 r z)`` unless overridden; no grousers, no slip-sinkage,
no terrain deformation memory.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SoilSpec:
    """Validated soil and contact-model parameters in SI units.

    Defaults are the Lunar Sourcebook Table 9.14 trafficability set (after
    Costes et al. 1972), the LRV design median ("soil type B"). All are uncertain
    by a factor of ~2 for real regolith; see module docstring.
    :meth:`lunar_regolith_firm` is a firmer literature preset.
    """

    cohesion_pa: float = 170.0
    friction_angle_deg: float = 35.0
    shear_modulus_m: float = 0.018
    lateral_shear_modulus_m: float | None = None
    sinkage_exponent: float = 1.0
    k_c_n_per_m_n1: float = 1400.0
    k_phi_n_per_m_n2: float = 820000.0
    contact_length_m: float | None = None
    max_sinkage_fraction: float = 0.5
    slip_velocity_floor_m_s: float = 0.05
    max_load_factor: float = 4.0
    name: str = "lunar-soil-simulant-wong2008"

    def __post_init__(self):
        positive = {
            "shear_modulus_m": self.shear_modulus_m,
            "sinkage_exponent": self.sinkage_exponent,
            "k_phi_n_per_m_n2": self.k_phi_n_per_m_n2,
            "slip_velocity_floor_m_s": self.slip_velocity_floor_m_s,
            "max_sinkage_fraction": self.max_sinkage_fraction,
            "max_load_factor": self.max_load_factor,
        }
        if self.lateral_shear_modulus_m is not None:
            positive["lateral_shear_modulus_m"] = self.lateral_shear_modulus_m
        if self.contact_length_m is not None:
            positive["contact_length_m"] = self.contact_length_m
        for key, value in positive.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"SoilSpec.{key} must be a number")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"SoilSpec.{key} must be finite and positive")
        for key in ("cohesion_pa", "k_c_n_per_m_n1", "friction_angle_deg"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"SoilSpec.{key} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"SoilSpec.{key} must be finite and non-negative")
        if not 0 < self.friction_angle_deg < 70:
            raise ValueError("SoilSpec.friction_angle_deg must lie in (0, 70)")
        if not self.sinkage_exponent < 3:
            raise ValueError("SoilSpec.sinkage_exponent must be below 3 (Bekker wheel formula)")
        if not self.max_sinkage_fraction <= 1:
            raise ValueError("SoilSpec.max_sinkage_fraction must lie in (0, 1]")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("SoilSpec.name must be a non-empty string")

    @classmethod
    def lunar_regolith_firm(cls, **overrides) -> SoilSpec:
        """Firmer lunar regolith: literature values, not field-calibrated.

        Cohesion and friction angle are the Lunar Sourcebook's recommended typical
        in-situ values for the top 15 cm of intercrater regolith (Table 9.12);
        the Bekker/Janosi moduli are the firm end of the LRV design ranges of
        Costes et al. (1972), i.e. Boeing soil type C1. Every value lies inside a
        published range; see :data:`LUNAR_REGOLITH_FIRM_SOURCES`.
        """
        values = {
            "cohesion_pa": 520.0,
            "friction_angle_deg": 42.0,
            "shear_modulus_m": 0.0102,
            "sinkage_exponent": 1.0,
            "k_c_n_per_m_n1": 2800.0,
            "k_phi_n_per_m_n2": 820000.0,
            "name": "lunar-regolith-firm-lit",
        }
        return cls(**(values | overrides))

    @property
    def lateral_modulus_m(self) -> float:
        return self.lateral_shear_modulus_m or self.shear_modulus_m

    def as_dict(self) -> dict:
        return asdict(self)


LUNAR_REGOLITH_FIRM_SOURCES = {
    "status": "literature values, not field-calibrated",
    "cohesion_pa": (
        "0.52 kPa: Lunar Sourcebook ch. 9 (Carrier, Olhoeft & Mendell 1991), Table 9.12, "
        "p. 510, recommended typical value for 0-15 cm depth, intercrater (range 0.44-0.62)"
    ),
    "friction_angle_deg": (
        "42 deg: Lunar Sourcebook Table 9.12, p. 510, 0-15 cm (range 41-43)"
    ),
    "shear_modulus_m": (
        "1.02 cm: lower bound of the LRV design range K = 1.78 +/- 0.76 cm, Costes, Farmer & "
        "George (1972) NASA TR R-401, as tabulated by Carrier (2006) sec. 2 (Boeing soil type C1)"
    ),
    "sinkage_exponent": "1: Costes et al. (1972) design value; Lunar Sourcebook Table 9.14, p. 529",
    "k_c_n_per_m_n1": (
        "2.8 kN/m^2 (0.28 N/cm^2): upper bound of the Costes et al. (1972) design range "
        "0-0.28 N/cm^2, Carrier (2006) sec. 2 (soil types C, C1)"
    ),
    "k_phi_n_per_m_n2": (
        "820 kN/m^3 (0.82 N/cm^3): Costes et al. (1972), the same for every LRV soil type; "
        "Lunar Sourcebook Table 9.14, p. 529"
    ),
    "lateral_shear_modulus_m": "= shear_modulus_m (assumption, no lunar source)",
    "caveat": (
        "Mixes in-situ Mohr-Coulomb strength (Table 9.12, from Apollo/Lunokhod penetrometer "
        "data) with LRV-era bevameter design moduli; Table 9.14's wheel-soil c_b, phi_b are "
        "lower (0.17 kPa, 35 deg). LRV performance was insensitive to the soil set "
        "(Carrier 2006 sec. 4)."
    ),
}


def slip_ratio(omega_r, v_x, floor):
    """Signed longitudinal slip in [-1, 1]: positive driving, negative braking.

    ``s = (omega*r - v_x) / max(|omega*r|, |v_x|, floor)``.
    """
    omega_r = np.asarray(omega_r, dtype=float)
    v_x = np.asarray(v_x, dtype=float)
    scale = np.maximum(np.maximum(np.abs(omega_r), np.abs(v_x)), floor)
    return np.clip((omega_r - v_x) / scale, -1.0, 1.0)


def shear_fraction(slip, length, modulus):
    """Patch-averaged Janosi-Hanamoto mobilised fraction, odd in ``slip``.

    With shear displacement ``j = |slip| * x`` along a patch of length ``L``,
    the mean of ``1 - exp(-j/K)`` is ``1 - K/(|s| L) * (1 - exp(-|s| L / K))``.
    Small-slip limit ``|s| L / (2K)``; tends to 1 as slip grows.
    """
    slip = np.asarray(slip, dtype=float)
    x = np.abs(slip) * np.asarray(length, dtype=float) / modulus
    small = x < 1e-6
    safe = np.where(small, 1.0, x)
    value = np.where(small, x / 2, 1.0 - (1.0 - np.exp(-safe)) / safe)
    return np.sign(slip) * value


def sinkage(normal_n, radius, width, spec: SoilSpec):
    """Bekker rigid-wheel static sinkage (m), clipped to ``max_sinkage_fraction * r``.

    ``z = [3 W / ((3 - n)(k_c + b k_phi) sqrt(2 r))]^(2/(2n+1))``.
    """
    n = spec.sinkage_exponent
    normal_n = np.maximum(np.asarray(normal_n, dtype=float), 0.0)
    modulus = spec.k_c_n_per_m_n1 + width * spec.k_phi_n_per_m_n2
    z = (3 * normal_n / ((3 - n) * modulus * math.sqrt(2 * radius))) ** (2 / (2 * n + 1))
    return np.minimum(z, spec.max_sinkage_fraction * radius)


def compaction_resistance(z, width, spec: SoilSpec):
    """Bekker compaction resistance ``b (k_c/b + k_phi) z^(n+1) / (n+1)`` (N)."""
    n = spec.sinkage_exponent
    modulus = spec.k_c_n_per_m_n1 + width * spec.k_phi_n_per_m_n2
    return modulus * np.asarray(z, dtype=float) ** (n + 1) / (n + 1)


def wheel_forces(normal_n, omega_r, v_x, v_y, radius, width, spec: SoilSpec):
    """Per-wheel soil force in the contact frame (pure numpy, vectorised).

    Returns ``(f_long, f_lat, details)``. ``f_long`` is along the rolling
    direction (positive forward), ``f_lat`` along the wheel axis direction used
    for ``v_y``. Zero normal load gives zero force.
    """
    normal_n = np.maximum(np.asarray(normal_n, dtype=float), 0.0)
    v_x = np.asarray(v_x, dtype=float)
    v_y = np.asarray(v_y, dtype=float)
    omega_r = np.asarray(omega_r, dtype=float)
    floor = spec.slip_velocity_floor_m_s
    z = sinkage(normal_n, radius, width, spec)
    if spec.contact_length_m is None:
        length = np.maximum(np.sqrt(2 * radius * z), 1e-4)
    else:
        length = np.full_like(z, spec.contact_length_m)
    loaded = normal_n > 0
    capacity = np.where(
        loaded,
        width * length * spec.cohesion_pa
        + normal_n * math.tan(math.radians(spec.friction_angle_deg)),
        0.0,
    )
    s = slip_ratio(omega_r, v_x, floor)
    tan_beta = v_y / np.maximum(np.abs(v_x), floor)
    f_long = capacity * shear_fraction(s, length, spec.shear_modulus_m)
    f_lat = -capacity * shear_fraction(tan_beta, length, spec.lateral_modulus_m)
    usage = np.hypot(f_long, f_lat) / np.where(capacity > 0, capacity, 1.0)
    scale = np.where(usage > 1.0, 1.0 / np.maximum(usage, 1e-12), 1.0)
    f_long = f_long * scale
    f_lat = f_lat * scale
    resistance = np.where(loaded, compaction_resistance(z, width, spec), 0.0)
    rolling = -resistance * np.clip(v_x / floor, -1.0, 1.0)
    details = {
        "slip": s,
        "tan_beta": tan_beta,
        "sinkage_m": z,
        "contact_length_m": length,
        "capacity_n": capacity,
        "traction_n": f_long,
        "resistance_n": rolling,
    }
    return f_long + rolling, f_lat, details


_DETAIL_KEYS = (
    "normal_n",
    "omega_r_m_s",
    "v_x_m_s",
    "v_y_m_s",
    "force_long_n",
    "force_lat_n",
    "slip",
    "tan_beta",
    "sinkage_m",
    "contact_length_m",
    "capacity_n",
    "traction_n",
    "resistance_n",
)


class _ScalarSoil:
    """Scalar transcription of :func:`wheel_forces` for the per-step hot path.

    With 4-6 wheels, per-call numpy overhead dominates the step; this mirrors
    the vectorised reference term by term (``tests/test_soil.py`` checks it).
    """

    def __init__(self, spec: SoilSpec, radius: float, width: float):
        n = spec.sinkage_exponent
        self.modulus = spec.k_c_n_per_m_n1 + width * spec.k_phi_n_per_m_n2
        self.sink_scale = 3 / ((3 - n) * self.modulus * math.sqrt(2 * radius))
        self.sink_power = 2 / (2 * n + 1)
        self.sink_cap = spec.max_sinkage_fraction * radius
        self.n1 = n + 1
        self.radius = radius
        self.width = width
        self.cohesion = spec.cohesion_pa
        self.tan_phi = math.tan(math.radians(spec.friction_angle_deg))
        self.k_x = spec.shear_modulus_m
        self.k_y = spec.lateral_modulus_m
        self.length = spec.contact_length_m
        self.floor = spec.slip_velocity_floor_m_s

    @staticmethod
    def _fraction(value, length, modulus):
        x = abs(value) * length / modulus
        f = x / 2 if x < 1e-6 else 1.0 - (1.0 - math.exp(-x)) / x
        return f if value > 0 else (-f if value < 0 else 0.0)

    def __call__(self, normal, omega_r, v_x, v_y):
        """Return ``(f_long, f_lat, slip, tan_beta, z, L, capacity, traction, rolling)``."""
        floor = self.floor
        z = min((self.sink_scale * normal) ** self.sink_power, self.sink_cap)
        length = self.length or max(math.sqrt(2 * self.radius * z), 1e-4)
        capacity = self.width * length * self.cohesion + normal * self.tan_phi
        scale = max(abs(omega_r), abs(v_x), floor)
        s = min(max((omega_r - v_x) / scale, -1.0), 1.0)
        tan_beta = v_y / max(abs(v_x), floor)
        f_long = capacity * self._fraction(s, length, self.k_x)
        f_lat = -capacity * self._fraction(tan_beta, length, self.k_y)
        usage = math.hypot(f_long, f_lat) / capacity
        if usage > 1.0:
            f_long /= usage
            f_lat /= usage
        rolling = -self.modulus * z**self.n1 / self.n1 * min(max(v_x / floor, -1.0), 1.0)
        return f_long + rolling, f_lat, s, tan_beta, z, length, capacity, f_long, rolling


def soil_authored(model) -> bool:
    """True when a portable rover model has soil-authored (``condim=1``) wheel geoms."""
    return any(
        model.geom(i).name.startswith("wheel_") and model.geom_condim[i] == 1
        for i in range(model.ngeom)
    )


class SoilModel:
    """Apply the soil force to one compiled rover model, for any of its data rows.

    The instance holds no per-world physics state, so one can serve a whole
    ``Batch``; ``last`` (diagnostics of the latest ``apply``) is only
    meaningful for single-threaded use.
    """

    def __init__(
        self, model, spec: SoilSpec, *, radius: float, width: float, backend: str = "scalar"
    ):
        """``backend="native"`` runs the same arithmetic in C with the GIL released (opt-in).

        The default ``"scalar"`` path is pure Python and is the reference. The native
        backend (:mod:`rille.soil_native`) is bit-identical to it and lets a threaded
        ``Batch`` scale, but needs a C compiler on first use.
        """
        import mujoco as mj

        if not isinstance(spec, SoilSpec):
            raise TypeError("soil must be a SoilSpec")
        if backend not in ("scalar", "native"):
            raise ValueError('SoilModel backend must be "scalar" or "native"')
        self.backend = backend
        self.mj = mj
        self.spec = spec
        self.radius = float(radius)
        self.width = float(width)
        self.terrain = int(model.geom("terrain").id)
        geoms = [i for i in range(model.ngeom) if model.geom(i).name.startswith("wheel_")]
        if not geoms or any(model.geom_condim[i] != 1 for i in geoms):
            raise ValueError("Soil contact needs a model authored with soil (condim=1 wheels)")
        self.wheel_geoms = np.array(geoms, dtype=int)
        self.wheel_bodies = model.geom_bodyid[self.wheel_geoms].copy()
        self._body_list = [int(b) for b in self.wheel_bodies]
        self.row_of_geom = {g: k for k, g in enumerate(geoms)}
        self.roots = [int(model.body_rootid[b]) for b in self.wheel_bodies]
        self.force_law = _ScalarSoil(spec, self.radius, self.width)
        weight = float(np.sum(model.body_mass)) * float(np.linalg.norm(model.opt.gravity))
        self.max_load_n = spec.max_load_factor * weight / len(geoms)
        self._last = None
        self._native = None
        self._native_valid = False
        if backend == "native":
            from .soil_native import NativeSoil

            self._native = NativeSoil(self, model)

    @property
    def last(self):
        """Per-wheel diagnostics of the latest ``apply`` as numpy arrays, or None."""
        if self._native is not None and self._last is None:
            if not self._native_valid:
                return None
            return {key: self._native.last[:, k].copy() for k, key in enumerate(_DETAIL_KEYS)}
        if self._last is None:
            return None
        return {key: np.array(column) for key, column in zip(_DETAIL_KEYS, zip(*self._last))}

    def apply(self, model, data):
        """Write soil forces for the next step into ``data.xfrc_applied``.

        Uses contacts, constraint forces, poses and ``cvel`` left by the previous
        ``mj_step`` (all evaluated at that step's start state).
        """
        if self._native is not None and hasattr(data, "_address"):
            self._last = None
            self._native_valid = bool(self._native.apply(model, data))
            return
        self._native_valid = False
        xfrc = data.xfrc_applied
        xfrc[self.wheel_bodies] = 0.0
        self._last = None
        ncon = data.ncon
        if ncon == 0:
            return
        contact = data.contact
        pairs = contact.geom[:ncon].tolist()
        addresses = contact.efc_address[:ncon].tolist()
        terrain = self.terrain
        lookup = self.row_of_geom
        wheels = len(lookup)
        load = [0.0] * wheels
        acc = [[0.0] * 6 for _ in range(wheels)]  # force-weighted point and normal sums
        efc_force = frame = pos = None
        for k, ((g1, g2), address) in enumerate(zip(pairs, addresses)):
            if address < 0 or terrain not in (g1, g2):
                continue
            row = lookup.get(g2 if g1 == terrain else g1)
            if row is None:
                continue
            if efc_force is None:
                efc_force = data.efc_force
                frame = contact.frame[:ncon, :3].tolist()
                pos = contact.pos[:ncon].tolist()
            f = float(efc_force[address])
            if f <= 0.0:
                continue
            # MuJoCo's contact normal points from geom1 to geom2; orient it terrain -> wheel.
            signed = f if g1 == terrain else -f
            p, n, a = pos[k], frame[k], acc[row]
            load[row] += f
            a[0] += f * p[0]
            a[1] += f * p[1]
            a[2] += f * p[2]
            a[3] += signed * n[0]
            a[4] += signed * n[1]
            a[5] += signed * n[2]
        if not any(load):
            return
        xmat = data.xmat
        xpos = data.xpos
        xipos = data.xipos
        cvel = data.cvel
        com = data.subtree_com
        rows = []
        for row, body in enumerate(self._body_list):
            normal = load[row]
            if normal <= 0.0:
                continue
            a = acc[row]
            px, py, pz = a[0] / normal, a[1] / normal, a[2] / normal
            nx, ny, nz = a[3], a[4], a[5]
            norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            nx, ny, nz = nx / norm, ny / norm, nz / norm
            _, ax, _, _, ay, _, _, az, _ = xmat[body].tolist()  # wheel spin axis = local y
            fx, fy, fz = ay * nz - az * ny, az * nx - ax * nz, ax * ny - ay * nx
            rolling_share = math.sqrt(fx * fx + fy * fy + fz * fz)  # sin(axis, normal)
            if rolling_share < 1e-6:
                continue  # pure sidewall contact: no rolling patch
            fx, fy, fz = fx / rolling_share, fy / rolling_share, fz / rolling_share
            lx, ly, lz = ny * fz - nz * fy, nz * fx - nx * fz, nx * fy - ny * fx
            wx, wy, wz, vx, vy, vz = cvel[body].tolist()
            hx, hy, hz = xpos[body].tolist()
            cx, cy, cz = com[self.roots[row]].tolist()
            dx, dy, dz = hx - cx, hy - cy, hz - cz
            vx += wy * dz - wz * dy  # cvel's linear part is at the root subtree COM
            vy += wz * dx - wx * dz
            vz += wx * dy - wy * dx
            v_x = vx * fx + vy * fy + vz * fz
            v_y = vx * lx + vy * ly + vz * lz
            omega_r = (wx * ax + wy * ay + wz * az) * self.radius
            # Single-step constraint spikes (wheel edge striking a heightfield cell) would
            # otherwise become a full-step explicit impulse; bound the load the soil sees,
            # and let only the tread (not a sidewall) share of the contact carry traction.
            out = self.force_law(min(normal, self.max_load_n), omega_r, v_x, v_y)
            f_long, f_lat = out[0] * rolling_share, out[1] * rolling_share
            gx = f_long * fx + f_lat * lx
            gy = f_long * fy + f_lat * ly
            gz = f_long * fz + f_lat * lz
            qx, qy, qz = xipos[body].tolist()
            rx, ry, rz = px - qx, py - qy, pz - qz
            xfrc[body] = (gx, gy, gz, ry * gz - rz * gy, rz * gx - rx * gz, rx * gy - ry * gx)
            rows.append((row, normal, omega_r, v_x, v_y, f_long, f_lat, *out[2:]))
        if rows:
            full = [(0.0,) * len(_DETAIL_KEYS)] * wheels
            for row, *values in rows:
                full[row] = tuple(values)
            self._last = full

    def step(self, model, data, nstep=1):
        """``mj_step`` with soil forces refreshed before every physics step."""
        if self._native is not None:
            # One ctypes call for all ``nstep`` steps; the GIL is released while it runs.
            if nstep > 0:
                self._last = None
                self._native_valid = bool(self._native.step(model, data, nstep))
            return
        for _ in range(nstep):
            self.apply(model, data)
            self.mj.mj_step(model, data)
