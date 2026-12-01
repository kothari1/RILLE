"""Run one local benchmark with the portable workload resource guards."""

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

ADMISSION_MODES = ("timed", "correctness")


class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class Utilization(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint) for name in ("gpu", "memory")]


class NvmlError(OSError):
    def __init__(self, name, code):
        super().__init__(f"{name} failed with NVML status {code}")
        self.code = code


class WindowsMemory(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        *[
            (name, ctypes.c_size_t)
            for name in (
                "commit_total",
                "commit_limit",
                "commit_peak",
                "physical_total",
                "physical_available",
                "system_cache",
                "kernel_total",
                "kernel_paged",
                "kernel_nonpaged",
                "page_size",
            )
        ],
        ("handles", ctypes.c_uint),
        ("processes", ctypes.c_uint),
        ("threads", ctypes.c_uint),
    ]


def windows_commit():
    info = WindowsMemory()
    info.size = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.K32GetPerformanceInfo(ctypes.byref(info), info.size):
        return {}
    return {
        "host_commit_bytes": info.commit_total * info.page_size,
        "host_commit_limit_bytes": info.commit_limit * info.page_size,
    }


class GpuProbe:
    def __init__(self):
        path = Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"
        self.library = ctypes.CDLL(str(path))
        self.call("nvmlInit_v2")
        self.handle = ctypes.c_void_p()
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, ctypes.byref(self.handle))

    def call(self, name, *args):
        code = getattr(self.library, name)(*args)
        if code:
            raise NvmlError(name, code)

    def scalar(self, name, *args):
        value = ctypes.c_uint()
        self.call(name, self.handle, *args, ctypes.byref(value))
        return value.value

    def sample(self):
        memory, utilization = Memory(), Utilization()
        self.call("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(memory))
        percent = status = None
        try:
            self.call("nvmlDeviceGetUtilizationRates", self.handle, ctypes.byref(utilization))
            percent = utilization.gpu
        except NvmlError as exc:
            status = exc.code
        return {
            "gpu_percent": percent,
            "gpu_utilization_nvml_status": status,
            "vram_mib": memory.used / 2**20,
            "vram_free_mib": memory.free / 2**20,
            "vram_total_mib": memory.total / 2**20,
            "power_w": self.scalar("nvmlDeviceGetPowerUsage") / 1000,
            "sm_mhz": self.scalar("nvmlDeviceGetClockInfo", 1),
            "mem_mhz": self.scalar("nvmlDeviceGetClockInfo", 2),
            "gpu_temp_c": self.scalar("nvmlDeviceGetTemperature", 0),
        }


def sample(path, probe, child=None):
    ram = psutil.virtual_memory()
    disk = shutil.disk_usage(path)
    row = {
        "host_ram_total": ram.total,
        "host_ram_available": ram.available,
        "ram_fraction": 1 - ram.available / ram.total,
        "disk_fraction": disk.used / disk.total,
        "disk_free": disk.free,
        "cpu_percent": psutil.cpu_percent(),
        "cpu_frequency_reported_mhz": getattr(psutil.cpu_freq(), "current", None),
    }
    row.update(windows_commit())
    row.update(probe.sample())
    if child:
        processes = [child, *child.children(recursive=True)]
        resident = private = 0
        for process in processes:
            try:
                memory = process.memory_info()
            except psutil.NoSuchProcess:
                continue
            resident += memory.rss
            private += memory.private
        row["child_tree_rss_bytes"] = resident
        row["child_tree_private_bytes"] = private
    return row


def refusal(row, gpu, initial, disk_percent, *, admission_mode="timed"):
    if row["ram_fraction"] >= 0.90:
        return "90% system RAM guard"
    if row.get("host_commit_limit_bytes", 0) and (
        row["host_commit_limit_bytes"] - row["host_commit_bytes"] < 512 * 2**20
    ):
        return "512 MiB system commit reserve guard"
    if row["disk_free"] < 20_000_000_000:
        return "20 GB free disk guard"
    if disk_percent is not None and row["disk_fraction"] >= disk_percent / 100:
        return f"{disk_percent}% drive occupancy guard"
    if row["gpu_temp_c"] >= 85:
        return "85 C GPU thermal guard"
    if gpu and row["vram_mib"] >= 0.90 * row["vram_total_mib"]:
        return "90% GPU memory guard"
    if gpu and initial and row["gpu_percent"] is None:
        return "GPU utilization unavailable at admission"
    if (
        gpu
        and initial
        and admission_mode == "timed"
        and (row["gpu_percent"] > 10 or row["vram_mib"] > 1700)
    ):
        return "GPU occupied at admission"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=480)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--max-disk-percent", type=int, choices=(80,))
    parser.add_argument("--admission-mode", choices=ADMISSION_MODES, default="timed")
    parser.add_argument("--sample-interval", type=float, choices=(0.25, 0.5, 1.0))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sample_interval = args.sample_interval or (1.0 if args.gpu else 0.5)
    args.output.mkdir(parents=True)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    start = time.perf_counter()
    process = None
    probe = None
    reason = None
    exit_code = 1
    initial_gpu = None
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = "1"
    with (
        (args.output / "resources.jsonl").open("x", encoding="utf-8") as trace,
        (args.output / "run.log").open("xb") as log,
    ):
        try:
            probe = GpuProbe()
            while True:
                initial = process is None
                if not initial and process.poll() is not None:
                    exit_code = process.returncode
                    break
                try:
                    row = sample(
                        args.output, probe, None if initial else psutil.Process(process.pid)
                    )
                except psutil.NoSuchProcess:
                    if not initial and process.poll() is not None:
                        exit_code = process.returncode
                        break
                    raise
                row["monotonic_s"] = time.perf_counter()
                row["wall_s"] = row["monotonic_s"] - start
                row["admission_mode"] = args.admission_mode
                if initial and args.gpu:
                    initial_gpu = {
                        "background_gpu_percent": row["gpu_percent"],
                        "used_mib": row["vram_mib"],
                        "free_mib": row["vram_free_mib"],
                    }
                trace.write(json.dumps(row) + "\n")
                trace.flush()
                reason = refusal(
                    row,
                    args.gpu,
                    initial,
                    args.max_disk_percent,
                    admission_mode=args.admission_mode,
                )
                if not reason and row["wall_s"] >= args.timeout:
                    reason = "wall timeout"
                if reason:
                    exit_code = 125
                    break
                if initial:
                    process = subprocess.Popen(
                        command, stdout=log, stderr=subprocess.STDOUT, env=env
                    )
                try:
                    exit_code = process.wait(timeout=sample_interval)
                    break
                except subprocess.TimeoutExpired:
                    pass
        except (OSError, ValueError, psutil.Error, subprocess.SubprocessError) as exc:
            reason = f"monitor failure: {exc}"
        finally:
            if process and process.poll() is None:
                children = psutil.Process(process.pid).children(recursive=True)
                for child in reversed(children):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                process.kill()
                process.wait()
            if probe is not None:
                try:
                    probe.call("nvmlShutdown")
                except OSError as exc:
                    reason = reason or f"monitor shutdown failure: {exc}"
                    exit_code = exit_code or 1
    result = {
        "exit_code": exit_code,
        "admission_mode": args.admission_mode,
        "initial_gpu": initial_gpu,
        "guard_reason": reason,
        "child_exit_code": None if process is None else process.returncode,
        "wall_s": time.perf_counter() - start,
    }
    (args.output / "owner.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
