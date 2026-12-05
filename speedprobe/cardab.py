"""Card A/B: each fixed-cache OpenFT card as the daemon serves it vs the no-spill setup (2026-11-22, follows splitab.py).

splitab.py showed the Groot hybrid slowdown is VRAM overcommit spilling into shared memory: desktop reserve auto +
--moe-cache-auto brought it back to 94-99 tok/s. The daemon's fixed-cache cards (--moe-cache-size N) can't take a global
FREETOKEN_DESKTOP_RESERVE_GB=auto, since the fres-* rows failed KV with a fixed cache. So per card:
  card    its stamped args (ctx + head + cache + args), exactly as ft-router.py builds them
  nospill the same with the cache dropped, + --moe-cache-auto --kv-reserve-tokens <ctx>, + DESKTOP_RESERVE_GB=auto
Env is the daemon's (ft-speedprobe BASE_ENV from FT-Daemon-021.cmd), vision off (the probe default). Stops at the first
GPU fault: touching a faulted GPU bugchecked the PC on 2026-11-21.

  py -u speedprobe\\cardab.py [--cards name,name] [--tests decode,p5k] [--prefix cab]
"""
import argparse, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SAVED = r"T:\robot\openft\state\saved.json"
FAULTS = ("launch failure", "illegal memory access", "hipError", "HIP error", "CUDA error", "device-side assert")
KEYS = ("Free memory after", "resolved moe_cache_size", "Allocating", "Desktop VRAM reserve", "Not enough memory", "ERROR", "WHY", "killed")


def head_args(c):  # copy of T:\robot\toggle\ft-router.py head_args, minus the cache
    h, a = c.get("head") or {}, []
    if h.get("kind") in ("mtp", "dflash"):
        a += ["--speculative-algorithm", h["kind"], "--speculative-num-steps", str(int(h.get("steps") or 3))]
        if h.get("path"):
            a += ["--speculative-draft-model-path", h["path"]]
    return a


def configs(names, reserve="auto"):
    cards = json.load(open(SAVED, encoding="utf-8")).get("cards") or {}
    out = []
    for n, c in cards.items():
        if c.get("state") != "stamped" or (names and n not in names):
            continue
        ctx = int(c["ctx"])
        common = ["--max-seq-len-override", str(ctx)] + head_args(c)
        extra = str(c.get("args") or "").split()
        if int(c.get("cache") or 0) <= 0:  # 2026-11-22: a cache-auto card without a reserve vs the same + the reserve flag
            if "--moe-cache-auto" in extra and "--desktop-reserve-gb" not in extra:
                out.append((n, "card", c["brain"], common + extra, []))
                out.append((n, "reserve", c["brain"], common + extra + ["--desktop-reserve-gb", reserve], []))
            continue
        out.append((n, "card", c["brain"], common + ["--moe-cache-size", str(int(c["cache"]))] + extra, []))
        out.append((n, "nospill", c["brain"], common + extra + ["--moe-cache-auto", "--kv-reserve-tokens", str(ctx)],
                    ["FREETOKEN_DESKTOP_RESERVE_GB=auto"]))
    return out


def rows(prefix, since):
    out = []
    with open(os.path.join(HERE, "results.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("name", "").startswith(prefix) and d.get("when", "") >= since:
                out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="", help="comma list of card names (default: every stamped fixed-cache card)")
    ap.add_argument("--tests", default="decode,p5k")
    ap.add_argument("--prefix", default="cab")
    ap.add_argument("--guard-profile", default="debug", help="gpu-guard profile; the daemon itself runs 'normal' (FT-Daemon-021.cmd)")
    ap.add_argument("--reserve", default="auto", help="--desktop-reserve-gb value for the cache-auto 'reserve' rows")
    ap.add_argument("--labels", default="", help="comma list of row labels to run (card,nospill,reserve; default all)")
    a = ap.parse_args()
    since = time.strftime("%Y-%m-%d %H:%M")
    labels = [x for x in a.labels.split(",") if x]
    order = [o for o in configs([n for n in a.cards.split(",") if n], a.reserve) if not labels or o[1] in labels]
    env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
    for i, (card, label, brain, args, kv) in enumerate(order, 1):
        name = f"{a.prefix}-{card[:14].lower()}-{label}"
        probe = ["py", "-u", "scripts/ft-speedprobe.py", name, "--model", brain, "--args", " ".join(args),
                 "--tests", a.tests, "--no-base-args"]
        for e in kv:
            probe += ["--env", e]
        cmd = ["py", "scripts/gpu-guard.py", "--name", name, "--profile", a.guard_profile, "--timeout", "1500", "--"] + probe
        print(f"[{i}/{len(order)}] {name}: {' '.join(args)} | {' '.join(kv)} ...", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = p.stdout.decode("utf-8", "replace").splitlines()
        log = os.path.join(HERE, name + ".log")  # the server's own log; its errors may not reach the probe's stdout
        if os.path.exists(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                lines += f.read().splitlines()
        tail = [l for l in lines if any(k in l for k in KEYS)]
        print(f"      exit {p.returncode} in {time.time() - t0:.0f} s" + "".join("\n      " + l[:220] for l in tail[-6:]), flush=True)
        fault = next((l for l in lines if any(k in l for k in FAULTS)), None)
        if fault:
            print(f"ABORT: GPU fault in {name}, skipping the rest. Reboot before any GPU work.\n      {fault[:220]}", flush=True)
            break
        if i < len(order):
            time.sleep(20)  # let VRAM and RAM settle between loads
    print("\nname                          decode   p5k prefill / decode   load s")
    for d in rows(a.prefix + "-", since):
        t = d.get("tests", {})
        dec, p5 = t.get("decode", {}), t.get("p5k", {})
        print(f"{d['name']:<29} {dec.get('decode_tps', '-'):>6}   {p5.get('prefill_tps', '-'):>7} / {p5.get('decode_tps', '-'):<7}   {d.get('load_s', '-'):>6}")
    print("done")


if __name__ == "__main__":
    main()
