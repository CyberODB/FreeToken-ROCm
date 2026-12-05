"""Split test for the Groot hybrid slowdown (2026-11-21, follows fusedab.py and the reserve test, rows fres-*).

Hybrid 0.85 with --moe-cache-size 5000 ran 96-103 tok/s on 11-07 with no FREETOKEN_* env, and 61-65 today on
win-rocm-022-up1 with the daemon launcher's env (BANK_CUDA_ALLOC, MAP_LOCKED_BANKS, SKIP_BANK_LOCK, pin budget)
while spilling ~2.7 GiB into shared memory. Four configs, each under gpu-guard.py, 64K, vision off:
  flags5000  today's spilled setup (daemon env, pin 15)
  bare5000   the 11-07 setup (daemon env cleared)
  flagsauto  daemon env, desktop reserve auto + --moe-cache-auto (no spill)
  bareauto   daemon env cleared, desktop reserve auto + --moe-cache-auto
An empty value counts as unset for all four FREETOKEN flags (engine.py:1841, host_banks.py:91/230/356).

  py -u speedprobe\\splitab.py [--rounds 1] [--tests decode,p5k]
Rows land in speedprobe\\results.jsonl (names spl-*); the table at the end reads them back.
"""
import argparse, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GROOT = "E:/ai-models/ft-models/GrootTeam_Groot-19B-A3B-261023-GGUF/Groot-19B-A3B-261023-GGUF-Q4_K_M.gguf"
CTX = ["--max-seq-len-override", "65536"]
HYB = ["--moe-strategy", "hybrid", "--memory-ratio", "0.85"]
AUTO = ["--moe-cpu-layers", "auto", "--moe-cache-auto"]
FLAGS = ["FREETOKEN_PIN_BUDGET_GB=15"]
BARE = ["FREETOKEN_PIN_BUDGET_GB=", "FREETOKEN_BANK_CUDA_ALLOC=", "FREETOKEN_MAP_LOCKED_BANKS=", "FREETOKEN_SKIP_BANK_LOCK="]
RES = ["FREETOKEN_DESKTOP_RESERVE_GB=auto"]
CONFIGS = [  # label, serve args, env, keep the probe's base args (--moe-cpu-layers auto --moe-cache-size 5000)
    ("flags5000", HYB, FLAGS, True),
    ("bare5000", HYB, BARE, True),
    ("flagsauto", HYB + AUTO, FLAGS + RES, False),
    ("bareauto", HYB + AUTO, BARE + RES, False),
    ("auto64k", HYB + AUTO + ["--kv-reserve-tokens", "65536"], FLAGS + RES, False),  # flagsauto with a usable 64K KV floor
]
KEYS = ("Free memory after", "resolved moe_cache_size", "Allocating", "Desktop VRAM reserve", "ERROR", "WHY", "killed", "recovered")
# A HIP launch failure leaves the GPU broken until a reboot; touching it again bugchecked the PC (0x119) on 2026-11-21.
FAULTS = ("launch failure", "illegal memory access", "hipError", "HIP error", "CUDA error", "device-side assert")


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
    ap.add_argument("--model", default=GROOT)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tests", default="decode,p5k")
    ap.add_argument("--configs", default=",".join(c[0] for c in CONFIGS), help="comma list of labels to run")
    ap.add_argument("--prefix", default="spl", help="row name prefix (a new one keeps reruns apart in the guard journal)")
    a = ap.parse_args()
    since = time.strftime("%Y-%m-%d %H:%M")
    want = a.configs.split(",")
    configs = [c for c in CONFIGS if c[0] in want]
    assert len(configs) == len(want), f"unknown config in {want}"
    order = []
    for r in range(a.rounds):
        order += [(r + 1, c) for c in (configs if r % 2 == 0 else configs[::-1])]
    env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
    for i, (rnd, (label, args, kv, base)) in enumerate(order, 1):
        name = f"{a.prefix}-{label}-{rnd}"
        probe = ["py", "-u", "scripts/ft-speedprobe.py", name, "--model", a.model, "--args", " ".join(args + CTX), "--tests", a.tests]
        probe += [] if base else ["--no-base-args"]
        for e in kv:
            probe += ["--env", e]
        cmd = ["py", "scripts/gpu-guard.py", "--name", name, "--timeout", "1500", "--"] + probe
        print(f"[{i}/{len(order)}] {name}: {' '.join(args)} | {' '.join(kv)} ...", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = p.stdout.decode("utf-8", "replace").splitlines()
        tail = [l for l in lines if any(k in l for k in KEYS)]
        print(f"      exit {p.returncode} in {time.time() - t0:.0f} s" + "".join("\n      " + l[:220] for l in tail[-6:]), flush=True)
        log = os.path.join(HERE, name + ".log")  # the server's own log; its errors may not reach the probe's stdout
        if os.path.exists(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                lines += f.read().splitlines()
        fault = next((l for l in lines if any(k in l for k in FAULTS)), None)
        if fault:
            print(f"ABORT: GPU fault in {name}, skipping the rest. Reboot before any GPU work.\n      {fault[:220]}", flush=True)
            break
        if i < len(order):
            time.sleep(20)  # let VRAM and RAM settle between loads
    print("\nname              decode   p5k prefill / decode   load s")
    for d in rows(a.prefix + "-", since):
        t = d.get("tests", {})
        dec, p5 = t.get("decode", {}), t.get("p5k", {})
        print(f"{d['name']:<17} {dec.get('decode_tps', '-'):>6}   {p5.get('prefill_tps', '-'):>7} / {p5.get('decode_tps', '-'):<7}   {d.get('load_s', '-'):>6}")
    print("done")


if __name__ == "__main__":
    main()
