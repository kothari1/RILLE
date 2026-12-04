"""MJWarp (GPU) port of the opt-in wheel-soil model in :mod:`rille.soil`.

:class:`SoilWarp` applies the same force law as :func:`rille.soil.wheel_forces`
to every world of an MJWarp batch, on device. Launch :meth:`SoilWarp.apply`
before each ``mujoco_warp.step`` (or use :meth:`SoilWarp.step`). Like
``SoilModel.apply`` it reads what the previous step left in ``Data``: the
wheel-terrain contacts, their constraint forces ``efc.force``, ``xquat``,
``xpos``, ``xipos``, ``cvel`` and ``subtree_com``. It writes the force and its
moment about the wheel body's COM into ``xfrc_applied``. There is no host
synchronisation, so the launches can be captured in a CUDA graph.

Two kernels run per call:

1. ``_gather`` runs over the contact buffer. Each wheel-terrain contact with a
   constraint row and a positive normal force claims a slot in its
   (world, wheel) list with an atomic counter. A wheel with more than
   ``MAX_CONTACTS_PER_WHEEL`` contacts sets that world's ``overflow`` flag; the
   extra contacts are dropped.
2. ``_wheel_force`` runs per (world, wheel). It sums the slots in a canonical
   order, sorted by contact position, then normal force. The atomic slot order
   therefore cannot change the float32 sums, and identical worlds give
   bit-identical forces. It then applies the CPU guards and force law term by
   term.

Arithmetic is float32 (MJWarp's ``float``). ``tests/test_soil_warp.py`` and
``scripts/soil_warp_check.py`` measure the agreement with the float64 CPU code.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .soil import SoilSpec, soil_authored

MAX_CONTACTS_PER_WHEEL = wp.constant(16)
DETAIL_KEYS = (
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
NDETAIL = wp.constant(len(DETAIL_KEYS))

# Force-law constants, in the order the kernels read them.
(
    _SINK_SCALE, _SINK_POWER, _SINK_CAP, _N1, _RADIUS, _WIDTH,
    _COHESION, _TAN_PHI, _K_X, _K_Y, _LENGTH, _FLOOR, _MODULUS, _MAX_LOAD,
) = (wp.constant(i) for i in range(14))  # fmt: skip
NPARAM = 14


def law_parameters(spec: SoilSpec, radius: float, width: float, max_load_n: float) -> np.ndarray:
    """Pack the constants of :class:`rille.soil._ScalarSoil` into a float array.

    ``contact_length_m = None`` is stored as 0 (chord length from sinkage).
    """
    if not isinstance(spec, SoilSpec):
        raise TypeError("soil must be a SoilSpec")
    n = spec.sinkage_exponent
    modulus = spec.k_c_n_per_m_n1 + width * spec.k_phi_n_per_m_n2
    values = np.zeros(NPARAM)
    values[_SINK_SCALE] = 3 / ((3 - n) * modulus * math.sqrt(2 * radius))
    values[_SINK_POWER] = 2 / (2 * n + 1)
    values[_SINK_CAP] = spec.max_sinkage_fraction * radius
    values[_N1] = n + 1
    values[_RADIUS] = radius
    values[_WIDTH] = width
    values[_COHESION] = spec.cohesion_pa
    values[_TAN_PHI] = math.tan(math.radians(spec.friction_angle_deg))
    values[_K_X] = spec.shear_modulus_m
    values[_K_Y] = spec.lateral_modulus_m
    values[_LENGTH] = spec.contact_length_m or 0.0
    values[_FLOOR] = spec.slip_velocity_floor_m_s
    values[_MODULUS] = modulus
    values[_MAX_LOAD] = max_load_n
    return values


@wp.func
def _fraction(value: float, length: float, modulus: float) -> float:
    """Patch-averaged Janosi-Hanamoto fraction, odd in ``value`` (float32-safe)."""
    x = wp.abs(value) * length / modulus
    f = float(0.0)
    if x < 0.05:
        # 1 - (1 - e^-x)/x = x/2 - x^2/6 + x^3/24 - x^4/120 + O(x^5); avoids cancellation.
        f = x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x * (1.0 / 120.0))))
    else:
        f = 1.0 - (1.0 - wp.exp(-x)) / x
    if value > 0.0:
        return f
    if value < 0.0:
        return -f
    return 0.0


@wp.func
def _law(normal: float, omega_r: float, v_x: float, v_y: float, p: wp.array(dtype=float)):
    """Same terms as ``_ScalarSoil.__call__``; returns the first eight outputs packed."""
    floor = p[_FLOOR]
    z = wp.min(wp.pow(p[_SINK_SCALE] * normal, p[_SINK_POWER]), p[_SINK_CAP])
    length = p[_LENGTH]
    if length <= 0.0:
        length = wp.max(wp.sqrt(2.0 * p[_RADIUS] * z), 1.0e-4)
    capacity = p[_WIDTH] * length * p[_COHESION] + normal * p[_TAN_PHI]
    scale = wp.max(wp.max(wp.abs(omega_r), wp.abs(v_x)), floor)
    s = wp.clamp((omega_r - v_x) / scale, -1.0, 1.0)
    tan_beta = v_y / wp.max(wp.abs(v_x), floor)
    f_long = capacity * _fraction(s, length, p[_K_X])
    f_lat = -capacity * _fraction(tan_beta, length, p[_K_Y])
    usage = wp.sqrt(f_long * f_long + f_lat * f_lat) / capacity
    if usage > 1.0:
        f_long = f_long / usage
        f_lat = f_lat / usage
    rolling = -p[_MODULUS] * wp.pow(z, p[_N1]) / p[_N1] * wp.clamp(v_x / floor, -1.0, 1.0)
    return f_long + rolling, f_lat, s, tan_beta, z, length, capacity, f_long, rolling


@wp.kernel
def law_kernel(
    inputs: wp.array2d(dtype=float),
    params: wp.array(dtype=float),
    out: wp.array2d(dtype=float),
):
    """Evaluate the force law on rows ``(normal, omega_r, v_x, v_y)`` (for tests)."""
    i = wp.tid()
    a, b, c, d, e, f, g, h, k = _law(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3], params)
    out[i, 0] = a
    out[i, 1] = b
    out[i, 2] = c
    out[i, 3] = d
    out[i, 4] = e
    out[i, 5] = f
    out[i, 6] = g
    out[i, 7] = h
    out[i, 8] = k


@wp.kernel
def _gather(
    nacon: wp.array(dtype=int),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_worldid: wp.array(dtype=int),
    contact_efc_address: wp.array2d(dtype=int),
    efc_force: wp.array2d(dtype=float),
    njmax: int,
    terrain: int,
    wheel_row: wp.array(dtype=int),
    counts: wp.array2d(dtype=int),
    slots: wp.array3d(dtype=int),
    overflow: wp.array(dtype=int),
):
    c = wp.tid()
    if c >= nacon[0]:
        return
    address = contact_efc_address[c, 0]
    if address < 0 or address >= njmax:
        return
    pair = contact_geom[c]
    if pair[0] != terrain and pair[1] != terrain:
        return
    other = pair[1]
    if pair[1] == terrain:
        other = pair[0]
    if other < 0:
        return
    row = wheel_row[other]
    if row < 0:
        return
    world = contact_worldid[c]
    if efc_force[world, address] <= 0.0:
        return
    k = wp.atomic_add(counts, world, row, 1)
    if k < MAX_CONTACTS_PER_WHEEL:
        slots[world, row, k] = c
    else:
        overflow[world] = 1


@wp.func
def _before(pa: wp.vec3, fa: float, pb: wp.vec3, fb: float) -> bool:
    """Strict lexicographic order on (pos.x, pos.y, pos.z, force)."""
    if pa[0] != pb[0]:
        return pa[0] < pb[0]
    if pa[1] != pb[1]:
        return pa[1] < pb[1]
    if pa[2] != pb[2]:
        return pa[2] < pb[2]
    return fa < fb


@wp.kernel
def _wheel_force(
    contact_pos: wp.array(dtype=wp.vec3),
    contact_frame: wp.array(dtype=wp.mat33),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_efc_address: wp.array2d(dtype=int),
    efc_force: wp.array2d(dtype=float),
    xquat: wp.array2d(dtype=wp.quat),
    xpos: wp.array2d(dtype=wp.vec3),
    xipos: wp.array2d(dtype=wp.vec3),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    subtree_com: wp.array2d(dtype=wp.vec3),
    terrain: int,
    bodies: wp.array(dtype=int),
    roots: wp.array(dtype=int),
    params: wp.array(dtype=float),
    counts: wp.array2d(dtype=int),
    slots: wp.array3d(dtype=int),
    xfrc_applied: wp.array2d(dtype=wp.spatial_vector),
    details: wp.array3d(dtype=float),
):
    world, row = wp.tid()
    body = bodies[row]
    n = wp.min(counts[world, row], MAX_CONTACTS_PER_WHEEL)
    counts[world, row] = 0  # ready for the next call without a memset
    for i in range(NDETAIL):
        details[world, row, i] = 0.0
    zero = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    xfrc_applied[world, body] = zero

    # Canonical-order sums: add contacts by ascending (pos, force) rank.
    load = float(0.0)
    point = wp.vec3(0.0, 0.0, 0.0)
    normal_sum = wp.vec3(0.0, 0.0, 0.0)
    for r in range(n):
        for i in range(n):
            ci = slots[world, row, i]
            pi = contact_pos[ci]
            fi = efc_force[world, contact_efc_address[ci, 0]]
            rank = int(0)
            for j in range(n):
                cj = slots[world, row, j]
                if _before(contact_pos[cj], efc_force[world, contact_efc_address[cj, 0]], pi, fi):
                    rank += 1
            if rank == r:
                frame = contact_frame[ci]
                signed = fi
                if contact_geom[ci][0] != terrain:
                    signed = -fi  # orient the geom1 -> geom2 normal terrain -> wheel
                load += fi
                point += fi * pi
                normal_sum += signed * wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])
    if load <= 0.0:
        return

    p = point / load
    norm = wp.length(normal_sum)
    if norm == 0.0:
        norm = 1.0
    nrm = normal_sum / norm
    q = xquat[world, body]  # MuJoCo order (w, x, y, z); spin axis = body y = rotation column 1
    axis = wp.vec3(
        2.0 * (q[1] * q[2] - q[0] * q[3]),
        q[0] * q[0] - q[1] * q[1] + q[2] * q[2] - q[3] * q[3],
        2.0 * (q[2] * q[3] + q[0] * q[1]),
    )
    fwd = wp.cross(axis, nrm)
    rolling_share = wp.length(fwd)  # sin(axis, normal)
    if rolling_share < 1.0e-6:
        return  # pure sidewall contact: no rolling patch
    fwd = fwd / rolling_share
    lat = wp.cross(nrm, fwd)
    v6 = cvel[world, body]
    w = wp.spatial_top(v6)
    v = wp.spatial_bottom(v6)
    v = v + wp.cross(w, xpos[world, body] - subtree_com[world, roots[row]])
    v_x = wp.dot(v, fwd)
    v_y = wp.dot(v, lat)
    omega_r = wp.dot(w, axis) * params[_RADIUS]
    f_tot, f_lat, s, tan_beta, z, length, capacity, traction, rolling = _law(
        wp.min(load, params[_MAX_LOAD]), omega_r, v_x, v_y, params
    )
    f_long = f_tot * rolling_share
    f_lat = f_lat * rolling_share
    g = f_long * fwd + f_lat * lat
    arm = p - xipos[world, body]
    xfrc_applied[world, body] = wp.spatial_vector(g, wp.cross(arm, g))
    details[world, row, 0] = load
    details[world, row, 1] = omega_r
    details[world, row, 2] = v_x
    details[world, row, 3] = v_y
    details[world, row, 4] = f_long
    details[world, row, 5] = f_lat
    details[world, row, 6] = s
    details[world, row, 7] = tan_beta
    details[world, row, 8] = z
    details[world, row, 9] = length
    details[world, row, 10] = capacity
    details[world, row, 11] = traction
    details[world, row, 12] = rolling


def wheel_geoms(model) -> np.ndarray:
    """Wheel geom ids of a portable rover model (names ``wheel_*``)."""
    return np.array(
        [i for i in range(model.ngeom) if model.geom(i).name.startswith("wheel_")], dtype=np.int32
    )


class SoilWarp:
    """Soil forces for every world of one MJWarp ``Data`` batch.

    ``model`` is the CPU ``mujoco.MjModel`` the MJWarp model was made from (it
    must be authored with soil); ``mjw_model`` and ``data`` are the
    ``mujoco_warp`` Model and Data. All buffers are allocated here, so
    :meth:`apply` only launches kernels and can be graph-captured.

    ``details`` is a device array (nworld, nwheel, len(DETAIL_KEYS)) with the
    per-wheel diagnostics of the latest call (zeros for unloaded wheels).
    ``overflow`` is a latched per-world flag: 1 means a wheel had more than
    ``MAX_CONTACTS_PER_WHEEL`` loaded contacts and some were dropped.
    """

    def __init__(self, model, mjw_model, data, spec: SoilSpec, *, radius: float, width: float):
        if not isinstance(spec, SoilSpec):
            raise TypeError("soil must be a SoilSpec")
        geoms = wheel_geoms(model)
        if not len(geoms) or any(model.geom_condim[i] != 1 for i in geoms):
            raise ValueError("Soil contact needs a model authored with soil (condim=1 wheels)")
        self.mjw_model, self.data, self.spec = mjw_model, data, spec
        self.radius, self.width = float(radius), float(width)
        self.nworld = int(data.nworld)
        self.nwheel = len(geoms)
        self.terrain = int(model.geom("terrain").id)
        row = np.full(model.ngeom, -1, dtype=np.int32)
        row[geoms] = np.arange(self.nwheel, dtype=np.int32)
        bodies = model.geom_bodyid[geoms].astype(np.int32)
        weight = float(np.sum(model.body_mass)) * float(np.linalg.norm(model.opt.gravity))
        self.max_load_n = spec.max_load_factor * weight / self.nwheel
        device = data.qpos.device
        self.wheel_bodies = bodies
        self._row = wp.array(row, dtype=int, device=device)
        self._bodies = wp.array(bodies, dtype=int, device=device)
        self._roots = wp.array(model.body_rootid[bodies].astype(np.int32), dtype=int, device=device)
        self.params = wp.array(
            law_parameters(spec, self.radius, self.width, self.max_load_n).astype(np.float32),
            dtype=float,
            device=device,
        )
        self._counts = wp.zeros((self.nworld, self.nwheel), dtype=int, device=device)
        self._slots = wp.zeros(
            (self.nworld, self.nwheel, MAX_CONTACTS_PER_WHEEL), dtype=int, device=device
        )
        self.overflow = wp.zeros(self.nworld, dtype=int, device=device)
        self.details = wp.zeros((self.nworld, self.nwheel, NDETAIL), dtype=float, device=device)

    def apply(self):
        """Launch the soil kernels; call before each ``mujoco_warp.step``."""
        d = self.data
        device = d.qpos.device
        wp.launch(
            _gather,
            dim=d.naconmax,
            inputs=[
                d.nacon,
                d.contact.geom,
                d.contact.worldid,
                d.contact.efc_address,
                d.efc.force,
                d.njmax,
                self.terrain,
                self._row,
                self._counts,
                self._slots,
                self.overflow,
            ],
            device=device,
        )
        wp.launch(
            _wheel_force,
            dim=(self.nworld, self.nwheel),
            inputs=[
                d.contact.pos,
                d.contact.frame,
                d.contact.geom,
                d.contact.efc_address,
                d.efc.force,
                d.xquat,
                d.xpos,
                d.xipos,
                d.cvel,
                d.subtree_com,
                self.terrain,
                self._bodies,
                self._roots,
                self.params,
                self._counts,
                self._slots,
                d.xfrc_applied,
                self.details,
            ],
            device=device,
        )

    def step(self, nstep: int = 1):
        """``mujoco_warp.step`` with soil forces refreshed before every physics step."""
        import mujoco_warp as mjw

        for _ in range(nstep):
            self.apply()
            mjw.step(self.mjw_model, self.data)

    def last(self) -> dict:
        """Host copy of ``details`` as {key: (nworld, nwheel) array} (synchronises)."""
        values = self.details.numpy()
        return {key: values[..., i] for i, key in enumerate(DETAIL_KEYS)}


def require_rigid(model, soil=None) -> None:
    """Refuse an MJWarp run of a soil-authored model that has no :class:`SoilWarp`.

    A model authored with soil has frictionless ``condim="1"`` wheels; stepped by
    plain ``mujoco_warp.step`` it has no traction. Call this wherever a CPU model
    is put on MJWarp.
    """
    if soil is None and soil_authored(model):
        raise ValueError(
            "This model is authored with rille.soil (condim=1 wheels, no wheel friction). "
            "Step it on MJWarp only through rille.soil_warp.SoilWarp, or author it without soil."
        )


def host_view(data, world: int = 0):
    """One world of an MJWarp ``Data`` as a duck-typed ``MjData`` for ``SoilModel.apply``.

    For validation only: it copies the device arrays to the host (synchronises).
    Contacts keep their global order filtered to ``world``; ``xmat`` is rebuilt from
    ``xquat`` in float64. The CPU model then sees exactly the MJWarp contact set and
    state, so ``SoilModel.apply`` on this view isolates the kernel's arithmetic.
    """
    from types import SimpleNamespace

    import mujoco as mj

    nacon = int(data.nacon.numpy()[0])
    mine = np.flatnonzero(data.contact.worldid.numpy()[:nacon] == world)
    quat = data.xquat.numpy()[world].astype(np.float64)
    xmat = np.empty((len(quat), 9))
    for body, q in enumerate(quat):
        mj.mju_quat2Mat(xmat[body], q)
    contact = SimpleNamespace(
        geom=data.contact.geom.numpy()[mine].astype(np.int64),
        efc_address=data.contact.efc_address.numpy()[mine, 0].astype(np.int64),
        frame=data.contact.frame.numpy()[mine].reshape(-1, 9).astype(np.float64),
        pos=data.contact.pos.numpy()[mine].astype(np.float64),
    )
    return SimpleNamespace(
        ncon=len(mine),
        contact=contact,
        efc_force=data.efc.force.numpy()[world].astype(np.float64),
        xmat=xmat,
        xpos=data.xpos.numpy()[world].astype(np.float64),
        xipos=data.xipos.numpy()[world].astype(np.float64),
        cvel=data.cvel.numpy()[world].astype(np.float64),
        subtree_com=data.subtree_com.numpy()[world].astype(np.float64),
        xfrc_applied=np.zeros((quat.shape[0], 6)),
    )
