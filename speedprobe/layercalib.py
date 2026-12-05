"""Per-model MoE layer calibration (2026-11-23): which layers miss the GPU slot cache most, measured on the card.

  py -u speedprobe/layercalib.py --card NAME [--tests decode,p5k] [--name calib-x] [--from-log speedprobe/x.log]

Runs one stamped mathprobe run (--moe-collect-stats + FREETOKEN_GRAPH_STAMPS, under gpu-guard) with FT_EXPERT_FREQ set,
reads the server log's "[graph-stamps] by layer hit%/fetch/cpu" lines, and writes speedprobe/layerprof/<model>.json:
  layers      per MoE layer: hit %, PCIe fetches, CPU-computed experts and misses (fetch + cpu) per decode step
  pin_order   MoE layer ids, most misses per step first (the layers that gain most from the pinned GPU path)
  layer_bytes expert-bank bytes per MoE layer from the GGUF header (layers can differ in quant)
  expert_counts  decode routing counts [layers, experts] from FT_EXPERT_FREQ, the --moe-cache-split profile:<file> format
The numbers are taken under the card's current pin/pool layout and its test prompts; re-run after changing either.
--from-log skips the run and parses an existing stamped log (no expert counts then).
"""
import argparse, importlib.util, json, os, re, subprocess, sys, time

REPO = r"E:\freetoken-021"
SAVED = r"T:\robot\openft\state\saved.json"
OUT = os.path.join(REPO, "speedprobe", "layerprof")
ROW = re.compile(r"(\d+):(\d+)%/([\d.]+)f/([\d.]+)c")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def parse_log(path):
    """{layer: [hit%, fetch, cpu] averaged over every by-layer report}, number of reports."""
    acc, n = {}, 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "by layer hit%/fetch/cpu:" not in line:
                continue
            n += 1
            for l, h, fe, c in ROW.findall(line.split("by layer hit%/fetch/cpu:", 1)[1]):
                a = acc.setdefault(int(l), [0.0, 0.0, 0.0, 0])
                a[0] += float(h); a[1] += float(fe); a[2] += float(c); a[3] += 1
    return {l: [a[0] / a[3], a[1] / a[3], a[2] / a[3]] for l, a in acc.items()}, n


def gguf_layer_bytes(model_path):
    """Expert-bank bytes per MoE layer (blk ids with *_exps tensors, in order), or None when not a readable GGUF."""
    if not str(model_path).lower().endswith(".gguf") or not os.path.isfile(model_path):
        return None
    spec = importlib.util.spec_from_file_location("ftfit", os.path.join(REPO, "scripts", "ft-fit.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _, tensors = m.read_header(model_path)
    by_blk = {}
    for t in tensors:
        g = re.match(r"blk\.(\d+)\.ffn_\w+_exps\.weight$", t["name"])
        if g:
            by_blk[int(g[1])] = by_blk.get(int(g[1]), 0) + int(t.get("nbytes") or 0)
    return [by_blk[b] for b in sorted(by_blk)] or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--tests", default="decode,p5k")
    ap.add_argument("--name", default="")
    ap.add_argument("--from-log", default="")
    a = ap.parse_args()
    card = json.load(open(SAVED, encoding="utf-8"))["cards"][a.card]
    model_path = card["brain"]
    model = os.path.basename(model_path).removesuffix(".gguf")
    name = a.name or "calib-" + slug(model)
    os.makedirs(OUT, exist_ok=True)
    freq = os.path.join(OUT, slug(model) + ".freq.json")
    if a.from_log:
        log = a.from_log
    else:
        if os.path.exists(freq):
            os.remove(freq)
        env = dict(os.environ, FT_EXPERT_FREQ=freq)
        cmd = ["py", "-u", os.path.join(REPO, "speedprobe", "mathprobe.py"), "--card", a.card, "--tests", a.tests, "--name", name]
        print(f"[calib] {a.card}: stamped run {name} ({a.tests})", flush=True)
        p = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL)
        if p.returncode:
            sys.exit(f"[calib] mathprobe exited {p.returncode}")
        log = os.path.join(REPO, "speedprobe", name + ".log")
    layers, reports = parse_log(log)
    if not layers:
        sys.exit(f"[calib] no by-layer stats in {log} (was the run stamped with --moe-collect-stats?)")
    ids = sorted(layers)
    num = ids[-1] + 1
    mid = (num - 1) / 2
    rows = [{"layer": l, "hit_pct": round(layers[l][0], 1), "fetch": round(layers[l][1], 2), "cpu": round(layers[l][2], 2),
             "miss": round(layers[l][1] + layers[l][2], 2)} for l in ids]
    order = [r["layer"] for r in sorted(rows, key=lambda r: (-r["miss"], abs(r["layer"] - mid), r["layer"]))]
    lb = gguf_layer_bytes(model_path)
    prof = {"version": 1, "kind": "ft-layer-profile", "model": model, "model_path": model_path, "card": a.card,
            "taken": time.strftime("%Y-%m-%dT%H:%M:%S"), "tests": a.tests, "source_log": log, "reports": reports,
            "num_moe_layers": num, "layers": rows, "pin_order": order}
    if lb and len(lb) > num:  # MTP / next-n heads carry experts after the decoder's MoE layers (Qwopus: blk.40)
        print(f"[calib] GGUF has {len(lb)} expert layers, stats have {num}; using the first {num} (extra = MTP head)", flush=True)
        lb = lb[:num]
    if lb and len(lb) == num:
        prof["layer_bytes"] = lb
    elif lb:
        print(f"[calib] GGUF has {len(lb)} expert layers, stats have {num}; layer_bytes left out", flush=True)
    if os.path.exists(freq):
        try:
            counts = json.load(open(freq, encoding="utf-8"))["decode"]
            if len(counts) == num and sum(map(sum, counts)) > 0:
                prof["expert_counts"] = counts
        except Exception as e:
            print(f"[calib] expert counts unreadable: {e}", flush=True)
    else:
        print("[calib] no FT_EXPERT_FREQ dump (env did not reach the server, or no prefill after decode)", flush=True)
    out = os.path.join(OUT, slug(model) + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=1)
    print(f"[calib] wrote {out}: {reports} reports, {num} MoE layers, expert_counts {'yes' if 'expert_counts' in prof else 'no'}")
    print("[calib] most misses/step: " + ", ".join(f"{r['layer']}:{r['miss']}" for r in sorted(rows, key=lambda r: -r["miss"])[:8]))
    print("[calib] fewest:           " + ", ".join(f"{r['layer']}:{r['miss']}" for r in sorted(rows, key=lambda r: r["miss"])[:5]))


if __name__ == "__main__":
    main()
