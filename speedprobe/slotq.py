"""Slot-value queue (2026-11-22, doc 29 follow-up): what one expert slot, the KV reserve and CPU threads are worth.

  py -u slotq.py [--reps 2] [--arms base,cs1400,...]

LFM2 card, restored Nov 7 bench profile, stamps + --moe-collect-stats (mathprobe.py), tests decode,p5k.
Arms (rows sq-<arm>-<rep> in results.jsonl, logs speedprobe/sq-*.log):
  base     the card as is (--moe-cache-auto, 1885 slots)
  cs1400 / cs1650   fixed --moe-cache-size (auto dropped): the hit-rate / tok/s slope per slot
  kv16k    --kv-reserve-tokens 16384: auto gives the freed KV to experts
  thr5 / thr8 / thr12   --moe-cpu-threads N (default 7): is 40.9 GB/s the RAM or the thread count
Stops at the first GPU fault (mathprobe prints ABORT).
"""
import argparse, subprocess, sys, time

ARMS = {
    "base": ("", ""),
    "cs1400": ("--moe-cache-size 1400", "--moe-cache-auto"),
    "cs1650": ("--moe-cache-size 1650", "--moe-cache-auto"),
    "kv16k": ("--kv-reserve-tokens 16384", ""),
    "thr5": ("--moe-cpu-threads 5", ""),
    "thr8": ("--moe-cpu-threads 8", ""),
    "thr12": ("--moe-cpu-threads 12", ""),
}

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--arms", default=",".join(ARMS))
a = ap.parse_args()
runs = [(arm, r) for r in range(1, a.reps + 1) for arm in a.arms.split(",")]  # interleaved, so drift hits every arm
t0, took = time.time(), []
for i, (arm, rep) in enumerate(runs, 1):
    eta = f"{sum(took) / len(took) * (len(runs) - i + 1) / 60:.0f} min" if took else "?"
    print(f"\n##### [{i}/{len(runs)}] sq-{arm}-{rep} | elapsed {(time.time() - t0) / 60:.1f} min | ETA {eta}", flush=True)
    extra, drop = ARMS[arm]
    s = time.time()
    p = subprocess.run(["py", "-u", "mathprobe.py", "--name", f"sq-{arm}-{rep}", "--tests", "decode,p5k",
                        f"--extra={extra}", f"--drop={drop}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode("utf-8", "replace")
    print("\n".join(l for l in out.splitlines() if "decode_tps" not in l)[-3000:], flush=True)
    took.append(time.time() - s)
    if "ABORT" in out:
        print("GPU fault: stopping. Reboot before any GPU work.", flush=True)
        sys.exit(1)
    time.sleep(20)
print("all done", flush=True)
