"""Sample GPU dedicated + shared memory for N seconds and print the max (doc 24 step 2).

Usage: py scripts\vram-sample.py [seconds]   (default 30)
Run with FreeToken OFF and the heavy desktop scene playing. Uses typeperf, no extra installs.
"""
import csv, io, subprocess, sys

secs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
C = [r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Adapter Memory(*)\Shared Usage"]
out = subprocess.run(["typeperf", *C, "-si", "1", "-sc", str(secs)], capture_output=True, text=True).stdout
rows = [r for r in csv.reader(io.StringIO(out)) if len(r) > 1]
head, data = rows[0], rows[1:]
best = {}
for r in data:
    for name, v in zip(head[1:], r[1:]):
        try:
            best[name] = max(best.get(name, 0.0), float(v))
        except ValueError:
            pass
print(f"{len(data)} samples over ~{secs} s; max per adapter (GiB):")
for name, v in sorted(best.items(), key=lambda kv: -kv[1]):
    if v > 0:
        kind = "dedicated" if "Dedicated" in name else "shared"
        print(f"  {v / 2**30:6.2f}  {kind:9}  {name.split('(')[1].split(')')[0]}")
