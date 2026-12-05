"""VRAM timeline for one live-stack card load: where does the engine peak above its cache budget, and does it scale with the prefill chunk?

Samples \\GPU Adapter Memory(*)\\Dedicated Usage once a second (typeperf) for the whole run of ft-speedprobe.py (under gpu-guard,
like cardab.py), and prints probe lines interleaved with the samples, only where usage moved by >= 0.05 GiB. Arms run in order:
  base   the card as stamped
  c4096  the card + --max-prefill-length 4096 (default chunk is 8192)
Stops at the first GPU fault.   py -u vramtl.py [--card NAME] [--tests decode,p25k] [--arms base,c4096]
"""
import argparse, csv, json, os, re, subprocess, threading, time
from datetime import datetime

REPO = r"E:\freetoken-021"
SAVED = r"T:\robot\openft\state\saved.json"
FAULTS = ("launch failure", "illegal memory access", "hipError", "HIP error", "CUDA error", "device-side assert")
ARM_ARGS = {"base": [], "c4096": ["--max-prefill-length", "4096"]}
GIB = 2 ** 30


def card_args(c):
    h, a = c.get("head") or {}, ["--max-seq-len-override", str(int(c["ctx"]))]
    if h.get("kind") in ("mtp", "dflash"):
        a += ["--speculative-algorithm", h["kind"], "--speculative-num-steps", str(int(h.get("steps") or 3))]
        if h.get("path"):
            a += ["--speculative-draft-model-path", h["path"]]
    if int(c.get("cache") or 0) > 0:
        a += ["--moe-cache-size", str(int(c["cache"]))]
    return a + str(c.get("args") or "").split()


def sampler(rows, stop):
    p = subprocess.Popen(["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-si", "1", "-sc", "1800"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    head = None
    for line in p.stdout:
        if stop.is_set():
            break
        r = next(csv.reader([line]), [])
        if len(r) < 2:
            continue
        if head is None:
            head = r
            continue
        try:
            ts = datetime.strptime(r[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
        except ValueError:
            ts = time.time()
        vals = []
        for v in r[1:]:
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(0.0)
        rows.append((ts, vals))
    p.kill()


def run_arm(name, cmd, env):
    rows, stop, events = [], threading.Event(), []
    t = threading.Thread(target=sampler, args=(rows, stop), daemon=True)
    t.start()
    time.sleep(4)  # desktop baseline before the server starts
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        events.append((time.time(), line.rstrip()))
    p.wait()
    time.sleep(3)
    stop.set()
    t.join(timeout=5)
    return p.returncode, rows, events


def report(rows, events):
    if not rows:
        print("      no typeperf samples")
        return
    col = max(range(len(rows[0][1])), key=lambda i: max(r[1][i] for r in rows))  # the dGPU is the adapter that peaks highest
    vals = [(ts, v[col] / GIB) for ts, v in rows]
    base = min(v for _, v in vals[:4])
    peak_ts, peak = max(vals, key=lambda x: x[1])
    keep = [e for e in events if re.search(r"prompt|decode|prefill|ready|loaded|listening|Uvicorn|ERROR", e[1], re.I)]
    out, last = [], None
    for ts, v in vals:
        if last is None or abs(v - last) >= 0.05:
            out.append((ts, f"      {time.strftime('%H:%M:%S', time.localtime(ts))}  {v:6.2f} GiB"))
            last = v
    out += [(ts, f"      {time.strftime('%H:%M:%S', time.localtime(ts))}  >> {l.strip()[:150]}") for ts, l in keep]
    for _, s in sorted(out):
        print(s)
    print(f"      desktop before load {base:.2f} GiB | peak {peak:.2f} GiB at {time.strftime('%H:%M:%S', time.localtime(peak_ts))}"
          f" | engine at peak {peak - base:.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="LFM2-24B-A2B-Q4_K_M-fit")
    ap.add_argument("--tests", default="decode,p25k")
    ap.add_argument("--arms", default="base,c4096")
    ap.add_argument("--prefix", default="vtl")
    a = ap.parse_args()
    c = json.load(open(SAVED, encoding="utf-8"))["cards"][a.card]
    arms = a.arms.split(",")
    t_start, done_s = time.time(), []
    print(f"card {a.card}\nargs {' '.join(card_args(c))}", flush=True)
    for i, arm in enumerate(arms, 1):
        name = f"{a.prefix}-{arm}"
        args = card_args(c) + ARM_ARGS[arm]
        env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
        env.pop("FT_LAUNCHER", None)
        probe = ["py", "-u", "scripts/ft-speedprobe.py", name, "--model", c["brain"], "--args", " ".join(args),
                 "--tests", a.tests, "--no-base-args"]
        cmd = ["py", "scripts/gpu-guard.py", "--name", name, "--profile", "debug", "--timeout", "1500", "--"] + probe
        el = time.time() - t_start
        eta = (sum(done_s) / len(done_s)) * (len(arms) - i + 1) if done_s else None
        print(f"[{i}/{len(arms)}] {name} | elapsed {el / 60:.1f} min | ETA {'?' if eta is None else f'{eta / 60:.0f} min'}", flush=True)
        t0 = time.time()
        rc, rows, events = run_arm(name, cmd, env)
        done_s.append(time.time() - t0)
        print(f"      exit {rc} in {done_s[-1]:.0f} s, {len(rows)} samples", flush=True)
        report(rows, events)
        lines = [l for _, l in events]
        log = os.path.join(REPO, "speedprobe", name + ".log")
        if os.path.exists(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                lines += f.read().splitlines()
        fault = next((l for l in lines if any(k in l for k in FAULTS)), None)
        if fault:
            print(f"ABORT: GPU fault in {name}. Reboot before any GPU work.\n      {fault[:220]}", flush=True)
            break
        if i < len(arms):
            time.sleep(20)
    print("done", flush=True)


if __name__ == "__main__":
    main()
