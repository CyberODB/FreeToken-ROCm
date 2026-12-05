"""Fused vs hybrid A/B on a model that fits in VRAM (2026-11-21, follows T:\\robot\\docs\\18 and the ft-fit ratio rule).

ft-fit keeps fused at the highest ratio that loads (0.90) and never races hybrid (ft-fit.py:599, :604). The same Groot
Q4_K_M file ran 92.0 tok/s hybrid 0.85 (11-07) and 67.5 fused 0.90 (11-12 card). This runs the three configs in one
session, two rounds with the order reversed, each under gpu-guard.py, at the fit's 64K context, vision off.

  py -u speedprobe\\fusedab.py [--model PATH] [--rounds 2] [--tests decode,p5k]
Rows land in speedprobe\\results.jsonl (names fab-*); the table at the end reads them back.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GROOT = "E:/ai-models/ft-models/GrootTeam_Groot-19B-A3B-261023-GGUF/Groot-19B-A3B-261023-GGUF-Q4_K_M.gguf"
CTX = ["--max-seq-len-override", "65536"]
CONFIGS = [  # label, serve args, keep the probe's base args (--moe-cpu-layers auto --moe-cache-size 5000)
    ("fused90", ["--moe-strategy", "fused", "--memory-ratio", "0.90"], False),
    ("fused85", ["--moe-strategy", "fused", "--memory-ratio", "0.85"], False),
    ("hybrid85", ["--moe-strategy", "hybrid", "--memory-ratio", "0.85"], True),
]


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
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tests", default="decode,p5k")
    a = ap.parse_args()
    since = time.strftime("%Y-%m-%d %H:%M")
    order = []
    for r in range(a.rounds):
        order += [(r + 1, c) for c in (CONFIGS if r % 2 == 0 else CONFIGS[::-1])]
    env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
    for i, (rnd, (label, args, base)) in enumerate(order, 1):
        name = f"fab-{label}-{rnd}"
        probe = ["py", "-u", "scripts/ft-speedprobe.py", name, "--model", a.model, "--args", " ".join(args + CTX), "--tests", a.tests]
        probe += [] if base else ["--no-base-args"]
        cmd = ["py", "scripts/gpu-guard.py", "--name", name, "--timeout", "1500", "--"] + probe
        print(f"[{i}/{len(order)}] {name}: {' '.join(args)} ...", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        tail = [l for l in p.stdout.decode("utf-8", "replace").splitlines() if any(k in l for k in ("Free memory after", "max_total_num_tokens", "ERROR", "Error", "WHY", "killed", "recovered"))]
        print(f"      exit {p.returncode} in {time.time() - t0:.0f} s" + "".join("\n      " + l[:220] for l in tail[-4:]), flush=True)
        if i < len(order):
            time.sleep(20)  # let VRAM and RAM settle between loads
    print("\nname              decode   p5k prefill / decode   load s   text start")
    ref = None
    for d in rows("fab-", since):
        t = d.get("tests", {})
        dec, p5 = t.get("decode", {}), t.get("p5k", {})
        txt = dec.get("text") or ""
        ref = ref if ref is not None else txt
        same = "same" if txt == ref else next((f"differs at char {k}" for k in range(min(len(txt), len(ref))) if txt[k] != ref[k]), "differs in length")
        print(f"{d['name']:<17} {dec.get('decode_tps', '-'):>6}   {p5.get('prefill_tps', '-'):>7} / {p5.get('decode_tps', '-'):<7}   {d.get('load_s', '-'):>6}   {same}")
    print("done")


if __name__ == "__main__":
    main()
