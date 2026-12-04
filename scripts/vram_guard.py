"""vram_guard.py — cooperative VRAM guardian for a SHARED GPU.

Owner-first policy (hard-coded rules, not best effort):

  R1  start   : refuse to start when free VRAM < HSI_VRAM_START_GIB (default 16.5)
  R2  low     : while running, if free VRAM < HSI_VRAM_LOW_GIB (default 5.5) ->
                release our cached blocks, and if still below -> os._exit(97)
  R3  27B     : if a foreign (not ours) process on the SAME GPU holds more than
                HSI_VRAM_FOREIGN_BIG_GIB (default 25 GiB) — i.e. the owner started
                a large LLM such as a 27B checkpoint (~61 GiB) — we yield at once
                unless free memory still covers both of us with margin
                (HSI_VRAM_FORCE_FIT=1 enables headroom coexistence, default on;
                set HSI_VRAM_FORCE_FIT=0 for strict veto).
  R4  growth  : if the foreign footprint grows by more than
                HSI_VRAM_GROWTH_GIB (default 12) above the value seen at start,
                we yield (a new job moved in).

Exit code 97 == yielded to the owner job. A marker file is left in logs/.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time

LOW_GIB = max(5.5, float(os.environ.get("HSI_VRAM_LOW_GIB", "5.5")))
START_MIN_GIB = max(float(os.environ.get("HSI_VRAM_START_GIB", "16.5")),
                    LOW_GIB + float(os.environ.get("HSI_VRAM_GIB", "12.0")) + 1.0)
FOREIGN_BIG_GIB = float(os.environ.get("HSI_VRAM_FOREIGN_BIG_GIB", "25.0"))
GROWTH_GIB = float(os.environ.get("HSI_VRAM_GROWTH_GIB", "12.0"))
POLL_S = float(os.environ.get("HSI_VRAM_POLL_S", "2.0"))
FORCE_FIT = os.environ.get("HSI_VRAM_FORCE_FIT", "1").strip().lower() not in ("0", "false", "no")
MARGIN_GIB = float(os.environ.get("HSI_VRAM_MARGIN_GIB", "4.0"))
YIELD_CODE = 97

_state = {"started": False, "min_free": float("inf"), "yields": 0, "log": None,
          "foreign0": None, "reason": ""}


def _torch():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception:
        return None


def _free_gib(torch):
    free, _ = torch.cuda.mem_get_info()
    return free / 2**30


def _target_gpu_id() -> str | None:
    """Resolve the single physical GPU index/UUID for nvidia-smi scoping on multi-GPU nodes."""
    for key in ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        val = os.environ.get(key, "").strip()
        if val and "," not in val:
            return val
    return None


def _gpu_procs():
    """[(pid, used_MiB)] for every process on the assigned GPU, via nvidia-smi."""
    try:
        cmd = ["nvidia-smi"]
        gpu_id = _target_gpu_id()
        if gpu_id is not None:
            cmd += ["-i", gpu_id]
        cmd += ["--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        procs = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                try:
                    procs.append((int(parts[0]), float(parts[1])))
                except ValueError:
                    pass
        return procs
    except Exception:
        return []


def _foreign_mib(procs, my_pid):
    return sum(m for p, m in procs if p != my_pid)


def _logdir():
    return os.environ.get("HSI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/logs"


def yield_now(torch, reason: str, free: float, extra: str = ""):
    _state["yields"] += 1
    _state["reason"] = reason
    marker = os.path.join(_logdir(), f"YIELDED_{os.getpid()}.txt")
    try:
        os.makedirs(_logdir(), exist_ok=True)
        with open(marker, "w") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} YIELD pid={os.getpid()} "
                    f"free={free:.2f}GiB reason={reason} {extra}\n"
                    f"procs={_gpu_procs()}\n")
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    print(f"[guard] YIELD: {reason} (free={free:.2f} GiB) -> releasing the GPU to the owner job",
          flush=True)
    os._exit(YIELD_CODE)


def start_guard(job_tag: str = "hsi") -> bool:
    if _state["started"]:
        return True
    torch = _torch()
    if torch is None:
        print("[guard] no CUDA visible -> CPU run, guard idle", flush=True)
        return False

    free0 = _free_gib(torch)
    procs0 = _gpu_procs()
    my = os.getpid()
    _state["foreign0"] = _foreign_mib(procs0, my)
    _state["min_free"] = free0
    print(f"[guard] start on {torch.cuda.get_device_name(0)}: free={free0:.2f} GiB "
          f"foreign={_state['foreign0']/1024:.2f} GiB procs={procs0}", flush=True)
    print(f"[guard] rules: low_water={LOW_GIB} GiB, 27B-detector={FOREIGN_BIG_GIB} GiB, "
          f"growth={GROWTH_GIB} GiB, force_fit={FORCE_FIT}", flush=True)
    if free0 < START_MIN_GIB:
        yield_now(torch, "insufficient free VRAM at start", free0)

    log = os.path.join(_logdir(), f"vram_trace_{job_tag}_{os.getpid()}.csv")
    try:
        os.makedirs(_logdir(), exist_ok=True)
        fh = open(log, "w")

        def _thread():
            fh.write("t,free_GiB,mine_alloc_GiB,mine_reserved_GiB,foreign_GiB\n")
            while True:
                try:
                    f = _free_gib(torch)
                    mine_r = torch.cuda.memory_reserved() / 2**30
                    foreign = _foreign_mib(_gpu_procs(), my) / 1024
                    _state["min_free"] = min(_state["min_free"], f)
                    fh.write(f"{time.strftime('%H:%M:%S')},{f:.3f},"
                             f"{torch.cuda.memory_allocated()/2**30:.3f},{mine_r:.3f},"
                             f"{foreign:.2f}\n")
                    fh.flush()

                    # R2 / R4 — free memory collapsing
                    if f < LOW_GIB:
                        torch.cuda.empty_cache()
                        f2 = _free_gib(torch)
                        if f2 < LOW_GIB:
                            yield_now(torch, "free VRAM below low-water mark", f2)
                        else:
                            print(f"[guard] recovered via empty_cache: {f:.2f} -> {f2:.2f} GiB",
                                  flush=True)

                    # R3 — the owner started a big model (e.g. 27B need ~61 GiB)
                    if foreign > FOREIGN_BIG_GIB:
                        need = LOW_GIB + mine_r + MARGIN_GIB
                        keep = FORCE_FIT and (f > need)
                        if not keep:
                            yield_now(torch, f"big foreign job ({foreign:.1f} GiB) and only "
                                             f"{f:.1f} GiB free (need {need:.1f})", f)
                        else:
                            print(f"[guard] coexisting: foreign {foreign:.1f} GiB, "
                                  f"free {f:.1f} GiB >= needed {need:.1f} GiB", flush=True)

                    # R4 — a new job moved in (owner footprint jumped)
                    if _state["foreign0"] is not None and \
                            foreign > _state["foreign0"] / 1024 + GROWTH_GIB and \
                            foreign <= FOREIGN_BIG_GIB:
                        yield_now(torch, f"foreign footprint jumped to {foreign:.1f} GiB", f)
                except SystemExit:
                    raise
                except Exception as exc:
                    print(f"[guard] telemetry poll warning: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(POLL_S)

        th = threading.Thread(target=_thread, name="vram-guard", daemon=True)
        th.start()
        _state.update(thread=th, log=log, started=True)
        print(f"[guard] watchdog active -> {log}", flush=True)
        return True
    except Exception as e:
        print(f"[guard] watchdog failed to start: {type(e).__name__}: {e}", flush=True)
        _state["started"] = True
        return True


def summary() -> str:
    return (f"[guard] min free VRAM = {_state['min_free']:.2f} GiB, yields = {_state['yields']}, "
            f"last reason = {_state['reason'] or '-'}")


def install_atexit_report():
    import atexit
    atexit.register(lambda: print(summary(), flush=True))
