"""Run one CUDA worker inside a shareable Slurm step with a VRAM reserve."""

import argparse
import csv
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time


RESERVE_MIB = 5 * 1024
YIELD_MIB = RESERVE_MIB + 512
YIELD_EXIT = 97


def gpu_memory(gpu):
    query = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=5,
    )
    [(uuid, name, total, free)] = csv.reader(query.stdout.splitlines(), skipinitialspace=True)
    if not uuid.startswith("GPU-") or "A800" not in name:
        raise ValueError(f"Expected a physical A800 for this Slurm step, got {name}")
    return uuid, int(total), int(free)


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run(args):
    gpu = os.environ.get("SLURM_STEP_GPUS", "")
    if not gpu and os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_STEP_ID", "batch") == "batch":
        gpu = os.environ.get("SLURM_JOB_GPUS", "")
    if not gpu or "," in gpu:
        raise ValueError("Start inside a Slurm step assigned exactly one GPU")
    uuid, total, free = gpu_memory(gpu)
    yield_mib = getattr(args, "yield_mib", YIELD_MIB)
    if free < yield_mib + args.peak_mib:
        print(f"[guard] Deferred at {free} MiB free, peak budget {args.peak_mib} MiB", flush=True)
        return YIELD_EXIT
    print(f"[guard] {uuid} total={total} MiB, free={free} MiB, "
          f"estimated peak={args.peak_mib} MiB, PyTorch cap={args.cap_mib} MiB, yield below {yield_mib} MiB", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--worker", str(args.cap_mib), *args.command],
        env=env, start_new_session=True,
    )
    low = free
    try:
        while proc.poll() is None:
            time.sleep(1)
            if proc.poll() is not None:
                break
            try:
                observed, _, free = gpu_memory(gpu)
                if observed != uuid:
                    raise ValueError("GPU assignment changed")
            except (subprocess.SubprocessError, OSError, ValueError) as e:
                print(f"[guard] GPU telemetry failed, releasing HSI worker: {e}", flush=True)
                return YIELD_EXIT
            low = min(low, free)
            if free < yield_mib:
                print(f"[guard] Yielding at {free} MiB free, releasing HSI worker", flush=True)
                return YIELD_EXIT
        return proc.returncode
    finally:
        if proc.poll() is None:
            stop(proc)
        print(f"[guard] Minimum observed free VRAM {low} MiB", flush=True)


def worker(cap_mib, command):
    import torch

    if torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0):
        raise RuntimeError("CUDA must see the assigned A800 only")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap_mib * 2**20 / total, 0)
    sys.argv = command
    runpy.run_path(command[0], run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(int(sys.argv[2]), sys.argv[3:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--peak-mib", type=int, required=True)
        parser.add_argument("--cap-mib", type=int, required=True)
        parser.add_argument("--yield-mib", type=int, default=YIELD_MIB)
        parser.add_argument("command", nargs=argparse.REMAINDER)
        opts = parser.parse_args()
        if not opts.command or not 0 < opts.cap_mib < opts.peak_mib:
            parser.error("Pass a Python entry point and a cap below the total peak budget")
        if opts.yield_mib < RESERVE_MIB:
            parser.error("Minimum free-memory floor is 5120 MiB")
        sys.exit(run(opts))
