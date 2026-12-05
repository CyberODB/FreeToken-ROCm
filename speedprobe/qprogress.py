"""Queue progress ticker (2026-11-22): one line a minute for the Tasks pane while profab -> recall -> slotq run.

  py -u qprogress.py [--every 60]

Reads the three logs, prints stage, X/N, elapsed and ETA, plus any guard stop or fault. Exits when slotq ends or a stage aborts.
"""
import argparse, os, re, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = [("profile A/B", "profab.log"), ("fp8 recall", "recall.log"), ("slot/thread queue", "slotq.log")]


def read(name):
    p = os.path.join(HERE, name)
    return open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else None


ap = argparse.ArgumentParser()
ap.add_argument("--every", type=int, default=60)
a = ap.parse_args()
seen_stops = set()
while True:
    parts, end = [], False
    for i, (label, log) in enumerate(STAGES, 1):
        t = read(log)
        if t is None:
            parts.append(f"{i}.{label}: waiting")
            continue
        if "ABORT" in t or "GPU fault: stopping" in t:
            parts.append(f"{i}.{label}: GPU FAULT, queue stopped")
            end = True
            break
        if re.search(r"^all done", t, re.M):
            parts.append(f"{i}.{label}: done")
            if i == len(STAGES):
                end = True
            continue
        hdr = re.findall(r"^##### \[?(?:arm )?(\d+)/(\d+)\]?[^\n]*?(?:ETA ([^\n]+))?$", t, re.M)
        sub = re.findall(r"^\[(\d+)/(\d+)\] ([^\n|]+)(?:\|[^\n]*ETA ([^\n]+))?", t, re.M)
        s = f"{i}.{label}: "
        if hdr:
            s += f"step {hdr[-1][0]}/{hdr[-1][1]}" + (f" (ETA {hdr[-1][2].strip()})" if hdr[-1][2] else "")
        if sub:
            s += f", sub {sub[-1][0]}/{sub[-1][1]} {sub[-1][2].strip()[:40]}"
        stops = len(re.findall(r"guard stopped|exit 4 in", t))
        if stops:
            s += f", {stops} run(s) stopped by guard (RAM/VRAM floor)"
        parts.append(s)
    print(time.strftime("%H:%M") + "  " + " | ".join(parts), flush=True)
    if end:
        break
    time.sleep(a.every)
