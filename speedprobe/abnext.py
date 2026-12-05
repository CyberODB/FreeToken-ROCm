"""Decode A/B: live stack (ft.cmd, ROCm 10.1 nightly) vs test stack (ft-next.cmd, ROCm 10.2.0), same card, interleaved.

Runs E:\\freetoken-021\\scripts\\ft-speedprobe.py under gpu-guard exactly as speedprobe\\cardab.py does; only FT_LAUNCHER
differs. One warm-up on the test stack first (its triton cache is empty), not counted. Stops at the first GPU fault.
  py -u abnext.py [--card NAME] [--reps 3] [--tests decode,p5k]
"""
import argparse, json, os, re, subprocess, time

REPO = r"E:\freetoken-021"
SAVED = r"T:\robot\openft\state\saved.json"
NEXT = r"E:\freetoken-next\bin\ft-next.cmd"
NEWP = r"C:\Users\CyberODB\.cache\freetoken\benchbw\GPU-30303030-3030-3038-3030-303030303030.json.new-20261122-1649"
OLD = r"C:\Users\CyberODB\.cache\freetoken\benchbw\GPU-30303030-3030-3038-3030-303030303030.json.bak-20261122"
FAULTS = ("launch failure", "illegal memory access", "hipError", "HIP error", "CUDA error", "device-side assert")


def card_args(c):
    h, a = c.get("head") or {}, ["--max-seq-len-override", str(int(c["ctx"]))]
    if h.get("kind") in ("mtp", "dflash"):
        a += ["--speculative-algorithm", h["kind"], "--speculative-num-steps", str(int(h.get("steps") or 3))]
        if h.get("path"):
            a += ["--speculative-draft-model-path", h["path"]]
    if int(c.get("cache") or 0) > 0:
        a += ["--moe-cache-size", str(int(c["cache"]))]
    return a + str(c.get("args") or "").split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="LFM2-24B-A2B-Q4_K_M-fit")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tests", default="decode,p5k")
    ap.add_argument("--prefix", default="abn")
    ap.add_argument("--arms", default="live,next,f1", help="live | next (ROCm 10.2 stack) | f1 (live + --moe-hybrid-max-fetch 1)")
    a = ap.parse_args()
    c = json.load(open(SAVED, encoding="utf-8"))["cards"][a.card]
    args = card_args(c)
    arms = a.arms.split(",")
    order = ([("next", "warm")] if "next" in arms else []) + [(s, str(r)) for r in range(1, a.reps + 1) for s in arms]
    since = time.strftime("%Y-%m-%d %H:%M")
    t_start, done_s = time.time(), []
    print(f"card {a.card}\nargs {' '.join(args)}", flush=True)
    for i, (stack, tag) in enumerate(order, 1):
        name = f"{a.prefix}-{stack}-{tag}"
        env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
        env.pop("FT_LAUNCHER", None)
        if stack == "next":
            env["FT_LAUNCHER"] = NEXT
        if stack == "new":
            env["FREETOKEN_BENCHBW_PATH"] = NEWP  # the 16:49 bench-bw profile
        if stack == "old":
            env["FREETOKEN_BENCHBW_PATH"] = OLD  # pre-bench profile (Nov 7 rows)
        run_args = args + (["--moe-hybrid-max-fetch", "1"] if stack == "f1" else [])
        probe = ["py", "-u", "scripts/ft-speedprobe.py", name, "--model", c["brain"], "--args", " ".join(run_args),
                 "--tests", a.tests, "--no-base-args"]
        cmd = ["py", "scripts/gpu-guard.py", "--name", name, "--profile", "debug", "--timeout", "1500", "--"] + probe
        el = time.time() - t_start
        eta = (sum(done_s) / len(done_s)) * (len(order) - i + 1) if done_s else None
        print(f"[{i}/{len(order)}] {name} | elapsed {el / 60:.1f} min | ETA {'?' if eta is None else f'{eta / 60:.0f} min'}", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        done_s.append(time.time() - t0)
        lines = p.stdout.decode("utf-8", "replace").splitlines()
        log = os.path.join(REPO, "speedprobe", name + ".log")
        if os.path.exists(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                lines += f.read().splitlines()
        tail = [l for l in lines if re.search(r"decode|prefill|resolved moe_cache_size|Not enough memory|ERROR|exited", l)]
        print(f"      exit {p.returncode} in {done_s[-1]:.0f} s" + "".join("\n      " + l[:200] for l in tail[-4:]), flush=True)
        fault = next((l for l in lines if any(k in l for k in FAULTS)), None)
        if fault:
            print(f"ABORT: GPU fault in {name}. Reboot before any GPU work.\n      {fault[:220]}", flush=True)
            break
        if i < len(order):
            time.sleep(20)
    print("\nname            decode tok/s   p5k prefill / decode   load s   cache slots")
    with open(os.path.join(REPO, "speedprobe", "results.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if not (d.get("name", "").startswith(a.prefix + "-") and d.get("when", "") >= since):
                continue
            t = d.get("tests", {})
            dec, p5 = t.get("decode", {}), t.get("p5k", {})
            slots = next((m.group(1) for l in d.get("load_lines", []) for m in [re.search(r"moe_cache_size\D*(\d+)", l)] if m), "-")
            print(f"{d['name']:<15} {str(dec.get('decode_tps', '-')):>12}   {str(p5.get('prefill_tps', '-')):>8} / {str(p5.get('decode_tps', '-')):<8}"
                  f"   {str(d.get('load_s', '-')):>6}   {slots}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
