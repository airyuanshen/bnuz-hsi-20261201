"""run_capped.py — launch any project entry point on a *shared* GPU with:

  * a hard allocator ceiling  (HSI_VRAM_GIB, default 12 GiB)  -> we can never
    request more than our budget, so the owner job keeps its headroom;
  * the cooperative watchdog  (scripts/vram_guard.py)         -> if the real free
    VRAM drops below HSI_VRAM_LOW_GIB (default 5.5 GiB) our process exits itself
    (code 97) and hands everything back to the owner job.

    python scripts/run_capped.py main.py train --preset champion_v3
    HSI_VRAM_GIB=10 HSI_VRAM_LOW_GIB=5.5 python scripts/run_capped.py main.py infer
"""
from __future__ import annotations

import os
import runpy
import sys

BUDGET = float(os.environ.get("HSI_VRAM_GIB", "12"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def install_cap():
    try:
        import torch
    except Exception:
        print("[cap] torch missing -> CPU run", flush=True)
        return False
    if not torch.cuda.is_available():
        print(f"[cap] no CUDA visible -> CPU run (budget {BUDGET} GiB unused)", flush=True)
        return False
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    frac = min(1.0, BUDGET / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    free, _ = torch.cuda.mem_get_info()
    print(f"[cap] GPU={torch.cuda.get_device_name(0)} total={total:.1f} GiB "
          f"free_now={free/2**30:.1f} GiB budget={BUDGET:.1f} GiB (fraction={frac:.3f})",
          flush=True)
    return True


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_capped.py <script.py> [args...]")
    has_gpu = install_cap()
    if has_gpu:
        import vram_guard
        vram_guard.install_atexit_report()
        vram_guard.start_guard(job_tag=os.environ.get("HSI_GUARD_TAG", "hsi"))
    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    try:
        runpy.run_path(target, run_name="__main__")
    except SystemExit as e:
        raise
    finally:
        if has_gpu:
            try:
                import vram_guard
                vram_guard.summary()
            except Exception:
                pass


if __name__ == "__main__":
    main()
