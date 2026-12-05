"""Bench-profile A/B over every card (2026-11-22): the 16:49 profile ("new") vs the restored Nov 7 profile ("live").

  py -u profab.py [--reps 2] [--cards a,b,...]

Runs abnext.py --arms new,live per card, prefix pf<i>. Stops at the first GPU fault (abnext prints ABORT).
"""
import argparse, json, subprocess, sys, time

SAVED = r"T:\robot\openft\state\saved.json"
SKIP = {"qwen3.8-35b-a3b-distill-gguf-iq3_m"}  # empty card: ctx 0, no args
DONE = {"LFM2-24B-A2B-Q4_K_M-fit"}  # measured already (abn3)

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--cards", default="")
a = ap.parse_args()
cards = a.cards.split(",") if a.cards else [k for k in json.load(open(SAVED, encoding="utf-8"))["cards"] if k not in SKIP | DONE]
t0, took = time.time(), []
for i, card in enumerate(cards, 1):
    eta = f"{sum(took) / len(took) * (len(cards) - i + 1) / 60:.0f} min" if took else "?"
    print(f"\n##### [{i}/{len(cards)}] {card} | elapsed {(time.time() - t0) / 60:.1f} min | ETA {eta}", flush=True)
    s = time.time()
    p = subprocess.Popen(["py", "-u", "abnext.py", "--card", card, "--arms", "new,live", "--reps", str(a.reps),
                          "--prefix", f"pf{i}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = ""
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace")
        out += line
        print(line, end="", flush=True)
    p.wait()
    took.append(time.time() - s)
    if "ABORT" in out:
        print("GPU fault: stopping. Reboot before any GPU work.", flush=True)
        sys.exit(1)
    time.sleep(20)
print("all done", flush=True)
