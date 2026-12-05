"""Per-token math probe (2026-11-22): one live-stack LFM2 run with in-graph phase timings and MoE hit-rate counters.

  py -u mathprobe.py [--card NAME] [--tests decode,p5k,p25k] [--name mp-stamps] [--no-stamps] [--extra "..."]

Runs scripts/ft-speedprobe.py under gpu-guard (like cardab.py) with FREETOKEN_GRAPH_STAMPS=1 (ms per phase every 64 decode
steps) and --moe-collect-stats (hits / PCIe fetches / CPU-computed experts per step). Prints the [graph-stamps] lines.
Stops at the first GPU fault.
"""
import argparse, json, os, re, subprocess, sys

REPO = r"E:\freetoken-021"
SAVED = r"T:\robot\openft\state\saved.json"
FAULTS = ("launch failure", "illegal memory access", "hipError", "HIP error", "CUDA error", "device-side assert")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abnext import card_args  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="LFM2-24B-A2B-Q4_K_M-fit")
    ap.add_argument("--tests", default="decode,p5k,p25k")
    ap.add_argument("--name", default="mp-stamps")
    ap.add_argument("--no-stamps", action="store_true", help="no stamps and no stats: the overhead baseline")
    ap.add_argument("--extra", default="", help="extra serve args")
    ap.add_argument("--drop", default="", help="card flags to remove (no value), comma list, e.g. --moe-cache-auto")
    a = ap.parse_args()
    c = json.load(open(SAVED, encoding="utf-8"))["cards"][a.card]
    drop = set(x for x in a.drop.split(",") if x)
    args = [x for x in card_args(c) if x not in drop] + a.extra.split()
    env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
    env.pop("FT_LAUNCHER", None)
    probe = ["py", "-u", "scripts/ft-speedprobe.py", a.name, "--model", c["brain"], "--tests", a.tests, "--no-base-args"]
    if not a.no_stamps:
        args += ["--moe-collect-stats"]
        probe += ["--env", "FREETOKEN_GRAPH_STAMPS=1"]
    probe += ["--args", " ".join(args)]
    cmd = ["py", "scripts/gpu-guard.py", "--name", a.name, "--profile", "debug", "--timeout", "1800", "--"] + probe
    print(f"card {a.card}\nargs {' '.join(args)}", flush=True)
    p = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = p.stdout.decode("utf-8", "replace").splitlines()
    log = os.path.join(REPO, "speedprobe", a.name + ".log")
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            lines += f.read().splitlines()
    strip = re.compile(r"\x1b\[[0-9;]*m")
    for l in lines:
        if re.search(r"graph-stamps\]|Prefill batch.*#new-token: [0-9]{3,}|decode_tps|prefill_tps", l):
            print(strip.sub("", l)[:400], flush=True)
    fault = next((l for l in lines if any(k in l for k in FAULTS)), None)
    print(f"exit {p.returncode}" + (f"\nABORT: GPU fault. Reboot before any GPU work.\n{fault[:220]}" if fault else ""), flush=True)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
