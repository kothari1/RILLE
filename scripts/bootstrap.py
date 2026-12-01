"""Install one RILLE workload into a fresh, isolated Python environment."""

import argparse
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCKS = {
    "core": None,
    "drive": "drive-py312.txt",
    "render": "warp.txt",
    "usd": "usd-py312.txt",
    "scaling": {
        "linux": "scaling-linux-py312.txt",
        "win32": "scaling-win-py312.txt",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=LOCKS, default="core")
    parser.add_argument("--venv", type=Path, help="Path for the new environment.")
    parser.add_argument("--installer", choices=("auto", "uv", "pip"), default="auto")
    args = parser.parse_args()

    version = sys.version_info[:2]
    if not (3, 11) <= version < (3, 14):
        parser.error("Use Python 3.11–3.13 for core, or Python 3.12 for an optional workload.")
    lock = LOCKS[args.profile]
    if lock is not None and (
        version != (3, 12)
        or sys.platform not in {"linux", "win32"}
        or platform.machine().lower() not in {"amd64", "x86_64"}
    ):
        parser.error("The optional workload locks support x86-64 Linux/Windows with CPython 3.12.")
    if isinstance(lock, dict):
        lock = lock[sys.platform]

    uv = shutil.which("uv")
    if args.installer == "uv" and uv is None:
        parser.error("Install uv first or select --installer pip.")
    folder = (args.venv or ROOT / f".venv-{args.profile}").resolve()
    if folder.exists():
        parser.error(f"Environment path already exists: {folder}. Choose a fresh --venv path.")
    venv.create(folder, with_pip=True)
    interpreter = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    use_uv = uv is not None and args.installer != "pip"
    install = [uv, "pip", "install", "--python", str(interpreter)] if use_uv else [
        str(interpreter), "-m", "pip", "install"
    ]
    if lock is not None:
        subprocess.run(
            [*install, "--only-binary", ":all:", "--require-hashes", "-r", str(ROOT / "locks" / lock)],
            check=True,
        )
    subprocess.run([*install, "--no-deps", str(ROOT)], check=True)
    subprocess.run([str(interpreter), "-m", "pip", "check"], check=True)
    print(f"RILLE {args.profile} environment: {folder}")
    print(f"Run: \"{interpreter}\" -m rille --help")


if __name__ == "__main__":
    main()
