"""Star catalogues: a deterministic synthetic sky and a user-supplied BSC5 loader.

BSC5 (Yale Bright Star Catalogue, WCSTools binary) is loaded from a path the user provides, with an
optional SHA-256 check. RILLE never ships or downloads it. The loader keeps proper motion.

Proper-motion convention: the WCSTools header documents XRPM as "R.A. proper motion (radians per year)"
without saying whether that is dRA/dt or mu_alpha*cos(dec). Checked against Hipparcos for Arcturus
(-1093.0 vs -1093.4 mas/yr), Vega (202.0 vs 200.9) and 61 Cyg A (4136 vs 4168): **XRPM is mu_alpha*cos(dec)**.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JULIAN_YEAR_S = 365.25 * 86400.0
PM_RA_IS_DRA_DT = False  # BSC5 XRPM is mu_alpha*cos(dec); see module docstring


@dataclass(frozen=True)
class Catalog:
    """Star directions at the catalog epoch (J2000.0) with proper motion. Arrays share one ordering."""

    number: np.ndarray  # catalog identifier (BSC: HR number)
    ra: np.ndarray  # rad, J2000.0
    dec: np.ndarray  # rad, J2000.0
    vmag: np.ndarray
    pm_ra: np.ndarray  # rad/yr, see module docstring
    pm_dec: np.ndarray  # rad/yr
    source: str
    sha256: str

    def __post_init__(self):
        n = len(self.number)
        for name in ("ra", "dec", "vmag", "pm_ra", "pm_dec"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"catalog column {name} has the wrong length")

    def brighter_than(self, limiting_vmag: float) -> "Catalog":
        keep = self.vmag <= limiting_vmag
        return Catalog(
            self.number[keep],
            self.ra[keep],
            self.dec[keep],
            self.vmag[keep],
            self.pm_ra[keep],
            self.pm_dec[keep],
            self.source,
            self.sha256,
        )

    def directions_at(self, years_since_j2000: float) -> np.ndarray:
        """Unit vectors (N, 3) in the catalog (J2000/ICRF) frame, proper motion applied linearly.

        Linear propagation in (RA, Dec) is accurate to well below 0.1 arcsec over decades for BSC stars,
        except within a few degrees of the celestial poles, where RA rates are ill-conditioned. Parallax and
        radial velocity are ignored (parallax < 0.8 arcsec for every BSC star).
        """
        dt = float(years_since_j2000)
        if PM_RA_IS_DRA_DT:
            ra = self.ra + self.pm_ra * dt
        else:
            ra = self.ra + self.pm_ra * dt / np.cos(self.dec)
        dec = self.dec + self.pm_dec * dt
        return radec_to_unit(ra, dec)


def radec_to_unit(ra, dec) -> np.ndarray:
    ra, dec = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bsc5(path, expected_sha256: str | None = None) -> Catalog:
    """Yale BSC5 in the WCSTools binary format (PC byte order, J2000).

    Header: 7 int32 (STAR0, STAR1, STARN, STNUM, MPROP, NMAG, NBENT); STARN < 0 means J2000 coordinates.
    Entries (32 bytes): XNO float32, SRA0 float64 (rad), SDEC0 float64 (rad), IS char[2], MAG int16 (V*100),
    XRPM float32, XDPM float32 (proper motion, rad/yr). Removed entries (zero position) are dropped.
    """
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"BSC5 hash mismatch: {digest} != {expected_sha256}")
    if len(data) < 28:
        raise ValueError("Not a BSC5 binary: header too short")
    _star0, _star1, starn, _stnum, _mprop, _nmag, nbent = struct.unpack("<7i", data[:28])
    if starn >= 0 or nbent != 32 or len(data) != 28 + 32 * abs(starn):
        raise ValueError("Not a J2000 BSC5 binary in PC byte order")
    rec = np.dtype(
        [
            ("xno", "<f4"),
            ("ra", "<f8"),
            ("dec", "<f8"),
            ("is", "S2"),
            ("mag", "<i2"),
            ("pm_ra", "<f4"),
            ("pm_dec", "<f4"),
        ]
    )
    stars = np.frombuffer(data, dtype=rec, offset=28, count=abs(starn))
    stars = stars[(stars["ra"] != 0.0) | (stars["dec"] != 0.0)]
    return Catalog(
        number=stars["xno"].astype(int),
        ra=stars["ra"].astype(float),
        dec=stars["dec"].astype(float),
        vmag=stars["mag"].astype(float) / 100.0,
        pm_ra=stars["pm_ra"].astype(float),
        pm_dec=stars["pm_dec"].astype(float),
        source="BSC5 (Hoffleit & Warren 1991), WCSTools binary",
        sha256=digest,
    )


SYNTHETIC_SHA256 = "0" * 64


def synthetic_catalog() -> Catalog:
    """The 80-star authored sky of ``companion._star_fixture()``.

    Directions are the fixture's ``direction_enu`` unit vectors (all in the cap z >= 0.55), returned
    as a Catalog whose ra/dec describe those vectors **in local ENU, not ICRF**. ``StarTracker``
    rotates them into ICRF once, at the site and epoch it is given, so the cap sits over the zenith
    at t = 0 and the stars are inertial afterwards. Visual magnitude is derived from the fixture's
    8-bit peak code as ``V = 3.5 + 2.5 log10(246 / peak)`` (V 3.5 to 4.8), an assumption of this
    port because the fixture stores no magnitudes.
    """
    from ...companion import _star_fixture

    sources = _star_fixture()[0]["sources"]
    d = np.array([s["direction_enu"] for s in sources], dtype=float)
    peak = np.array([s["peak_code"] for s in sources], dtype=float)
    return Catalog(
        number=np.array([s["id"] for s in sources], dtype=int),
        ra=np.arctan2(d[:, 1], d[:, 0]),
        dec=np.arcsin(d[:, 2]),
        vmag=3.5 + 2.5 * np.log10(246.0 / peak),
        pm_ra=np.zeros(len(d)),
        pm_dec=np.zeros(len(d)),
        source="RILLE authored synthetic star fixture (companion._star_fixture)",
        sha256=SYNTHETIC_SHA256,
    )
