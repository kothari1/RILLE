"""Native (C) backend for :class:`rille.soil.SoilModel` (opt-in, ``backend="native"``).

The scalar Python soil path holds the GIL for ~55 us per physics step, so a threaded
``Batch`` does not scale with soil on. This backend runs the same arithmetic
(``_soil_native.c``, a term-by-term transcription of ``SoilModel.apply`` and
``_ScalarSoil``) together with ``mj_step`` inside one ctypes call per window. ctypes
releases the GIL for the call, so worker threads step soil worlds concurrently.

The C file is compiled on first use against the installed MuJoCo headers and cached
(``RILLE_CACHE_DIR``, default ``%LOCALAPPDATA%/rille/cache`` or ``~/.cache/rille``).
It needs a C compiler: MSVC Build Tools on Windows (found the way setuptools finds
it), ``cc``/``gcc``/``clang`` elsewhere (``CC`` is honoured). Floating-point
contraction is disabled so no FMA changes the rounding, and the shared library uses
the same C runtime ``exp``/``pow``/``sqrt`` as CPython's ``math`` module; ``math.hypot``
is transcribed from CPython. Results are bit-identical to the scalar backend on the
platforms tested (``tests/test_soil_native.py``); see ``docs/soil.md``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path

import numpy as np

ABI = 1
MAX_WHEELS = 16
DETAIL = 13
SOURCE = Path(__file__).with_name("_soil_native.c")

_lock = threading.Lock()
_library = None


class NativeSoilUnavailable(RuntimeError):
    """The native soil backend could not be built or loaded."""


_STEP_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)


class Params(ctypes.Structure):
    _fields_ = [
        *[
            (name, ctypes.c_double)
            for name in (
                "modulus",
                "sink_scale",
                "sink_power",
                "sink_cap",
                "n1",
                "radius",
                "width",
                "cohesion",
                "tan_phi",
                "k_x",
                "k_y",
                "length",
                "floor_v",
                "max_load_n",
            )
        ],
        ("terrain", ctypes.c_int),
        ("nwheel", ctypes.c_int),
        ("ngeom", ctypes.c_int),
        ("body", ctypes.c_int * MAX_WHEELS),
        ("root", ctypes.c_int * MAX_WHEELS),
        ("row_of_geom", ctypes.POINTER(ctypes.c_int)),
        ("mj_step", ctypes.c_void_p),
    ]


def _cache_dir() -> Path:
    if os.environ.get("RILLE_CACHE_DIR"):
        return Path(os.environ["RILLE_CACHE_DIR"])
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "rille" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rille"


def _mujoco_paths():
    import mujoco

    root = Path(mujoco.__file__).parent
    if sys.platform == "win32":
        names = ["mujoco.dll"]
    elif sys.platform == "darwin":
        names = sorted(p.name for p in root.glob("libmujoco*.dylib"))
    else:
        names = sorted(p.name for p in root.glob("libmujoco.so*"))
    libs = [root / n for n in names if (root / n).exists()]
    if not libs:
        raise NativeSoilUnavailable(f"no MuJoCo shared library found in {root}")
    return mujoco, root / "include", libs[0]


def _compile(source: Path, include: Path, target: Path) -> None:
    try:
        from setuptools._distutils.ccompiler import new_compiler
        from setuptools._distutils.errors import DistutilsError
        from setuptools._distutils.sysconfig import customize_compiler
    except ImportError as error:  # pragma: no cover - setuptools ships with every venv here
        raise NativeSoilUnavailable("setuptools is needed to drive the C compiler") from error
    compiler = new_compiler()
    if compiler.compiler_type == "msvc":
        flags = ["/O2", "/fp:precise"]  # x64 MSVC emits no FMA without /arch:AVX2
    else:
        customize_compiler(compiler)
        flags = ["-O2", "-fPIC", "-ffp-contract=off", "-fno-fast-math", "-std=c99"]
    with tempfile.TemporaryDirectory(dir=target.parent) as build:
        try:
            objects = compiler.compile(
                [str(source)], output_dir=build, include_dirs=[str(include)], extra_preargs=flags
            )
            out = Path(build) / target.name
            compiler.link(compiler.SHARED_OBJECT, objects, str(out))
        except (DistutilsError, OSError) as error:
            raise NativeSoilUnavailable(
                "could not compile the native soil backend (needs MSVC Build Tools on Windows "
                f"or a C compiler elsewhere): {error}"
            ) from error
        try:
            os.replace(out, target)
        except OSError:
            if not target.exists():  # another process won the race otherwise
                raise


def load():
    """Build (once, cached) and load the native library; return ``(lib, mj_step address)``."""
    global _library
    with _lock:
        if _library is not None:
            return _library
        mujoco, include, mjlib = _mujoco_paths()
        source = SOURCE.read_bytes()
        key = hashlib.sha256(
            source
            + mujoco.__version__.encode()
            + sysconfig.get_platform().encode()
            + sys.version.encode()
        ).hexdigest()[:16]
        suffix = ".dll" if sys.platform == "win32" else ".so"
        directory = _cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"rille_soil_native_{key}{suffix}"
        if not target.exists():
            _compile(SOURCE, include, target)
        lib = ctypes.CDLL(str(target))
        if lib.rille_soil_abi() != ABI:
            raise NativeSoilUnavailable("native soil library ABI mismatch; clear the cache")
        header = lib.rille_soil_mujoco_header()
        if header != mujoco.mj_version():
            raise NativeSoilUnavailable(
                f"native soil built for MuJoCo {header}, running {mujoco.mj_version()}"
            )
        if lib.rille_soil_params_size() != ctypes.sizeof(Params):
            raise NativeSoilUnavailable("native soil parameter layout mismatch")
        core = ctypes.CDLL(str(mjlib))
        core.mj_version.restype = ctypes.c_int
        if core.mj_version() != mujoco.mj_version():
            raise NativeSoilUnavailable(f"{mjlib} is not the MuJoCo the bindings loaded")
        step = ctypes.cast(core.mj_step, ctypes.c_void_p).value
        pointer = ctypes.POINTER(Params)
        lib.rille_soil_step.argtypes = [
            pointer,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.rille_soil_step.restype = ctypes.c_int
        lib.rille_soil_apply.argtypes = [pointer, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.rille_soil_apply.restype = ctypes.c_int
        lib.rille_soil_force_law.argtypes = [pointer, *[ctypes.c_double] * 4, ctypes.c_void_p]
        lib.rille_soil_force_law.restype = None
        lib.rille_soil_hypot.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.rille_soil_hypot.restype = ctypes.c_double
        _library = (lib, step, core)
        return _library


class NativeSoil:
    """Per-``SoilModel`` native state: parameters, geom lookup and a diagnostics buffer."""

    def __init__(self, soil, model):
        lib, step, self._core = load()
        if len(soil.wheel_geoms) > MAX_WHEELS:
            raise NativeSoilUnavailable(f"native soil supports at most {MAX_WHEELS} wheels")
        law = soil.force_law
        self.lib = lib
        self.row_of_geom = np.full(model.ngeom, -1, dtype=np.intc)
        self.row_of_geom[soil.wheel_geoms] = np.arange(len(soil.wheel_geoms), dtype=np.intc)
        p = Params()
        for name in (
            "modulus",
            "sink_scale",
            "sink_power",
            "sink_cap",
            "n1",
            "radius",
            "width",
            "cohesion",
            "tan_phi",
            "k_x",
            "k_y",
        ):
            setattr(p, name, float(getattr(law, name)))
        p.length = float(law.length) if law.length else 0.0
        p.floor_v = float(law.floor)
        p.max_load_n = float(soil.max_load_n)
        p.terrain = soil.terrain
        p.nwheel = len(soil.wheel_geoms)
        p.ngeom = model.ngeom
        for k, (body, root) in enumerate(zip(soil._body_list, soil.roots)):
            p.body[k] = body
            p.root[k] = root
        p.row_of_geom = self.row_of_geom.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        p.mj_step = step
        self.params = p
        self.ref = ctypes.byref(p)
        self.last = np.zeros((p.nwheel, DETAIL))
        self.last_address = self.last.ctypes.data

    def step(self, model, data, nstep):
        return self.lib.rille_soil_step(
            self.ref, model._address, data._address, int(nstep), self.last_address
        )

    def apply(self, model, data):
        return self.lib.rille_soil_apply(self.ref, model._address, data._address, self.last_address)

    def force_law(self, normal, omega_r, v_x, v_y):
        out = np.empty(9)
        self.lib.rille_soil_force_law(self.ref, normal, omega_r, v_x, v_y, out.ctypes.data)
        return tuple(out.tolist())
