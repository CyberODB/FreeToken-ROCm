"""FP8 KV recall test (2026-11-22): bf16 KV vs --kv-cache-dtype fp8_per_token_head on one card, real text.

  py -u recall.py [--card NAME] [--arms bf16,fp8] [--ctx 8000,24000,48000]

Haystack: the repo's own markdown (E:/freetoken-021 docs + T:/robot/docs), fixed order, cut to each context size on the
server's tokenizer. Five needles ("the access code for locker NAME is CODE") at depths 5/25/50/75/95%. One question per
needle (temp 0, 40 tokens), plus one 200-token summary per context to catch looping (distinct-trigram ratio).
Each arm is one server under gpu-guard. Rows go to speedprobe/recall.jsonl. Stops at the first GPU fault.
"""
import argparse, glob, importlib.util, json, os, random, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SAVED = r"T:\robot\openft\state\saved.json"
OUTF = os.path.join(HERE, "recall.jsonl")
FAULTS = ("launch failure", "illegal memory access", "hipError", "HIP error", "CUDA error", "device-side assert")
DEPTHS = (0.05, 0.25, 0.50, 0.75, 0.95)
NAMES = ("Kestrel", "Juniper", "Halcyon", "Marlow", "Tamsin")
ARM_ARGS = {"bf16": [], "fp8": ["--kv-cache-dtype", "fp8_per_token_head"],
            # 2026-11-23 48K collapse check: the default prefill chunk is 8192; does the chunk size move the break?
            "chunk2048": ["--max-prefill-length", "2048"], "chunk32k": ["--max-prefill-length", "32768"]}
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # piped stdout is cp1252: a model's U+FFFD killed the 1122 run
from abnext import card_args  # noqa: E402

_spec = importlib.util.spec_from_file_location("ftsp", os.path.join(REPO, "scripts", "ft-speedprobe.py"))
sp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sp)


def corpus():
    files = sorted(glob.glob(os.path.join(REPO, "docs", "**", "*.md"), recursive=True))
    files += [os.path.join(REPO, f) for f in ("README.md", "CONTRIBUTING.md")]
    files += sorted(glob.glob(r"T:\robot\docs\*.md"))
    parts = []
    for f in files:
        try:
            parts.append(f"\n\n===== {os.path.basename(f)} =====\n\n" + open(f, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    return "".join(parts)


def needles(ctx):
    r = random.Random(ctx)
    return [(n, f"{r.randrange(1000, 9999)}-{r.choice('BCDFGHJKLMNPQRSTVWXZ')}{r.choice('BCDFGHJKLMNPQRSTVWXZ')}-{r.randrange(10, 99)}")
            for n in NAMES]


def build(text, nchars, ctx):
    hay = text[:nchars]
    out, prev = [], 0
    for d, (name, code) in zip(DEPTHS, needles(ctx)):
        at = hay.find("\n\n", int(len(hay) * d))
        at = int(len(hay) * d) if at < 0 else at
        out += [hay[prev:at], f"\n\nNote for the record: the access code for locker {name} is {code}.\n"]
        prev = at
    return "".join(out + [hay[prev:]])


def question(hay, q):
    return hay + "\n\n----------\nThe text above is a pile of documents. " + q


def trigram_ratio(t):
    w = t.split()
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return round(len(set(tri)) / len(tri), 3) if tri else None


def serve(a):
    busy = sp.gpu_busy()
    if busy:
        sys.exit(f"GPU busy: {busy}. Stop it first.")
    c = json.load(open(SAVED, encoding="utf-8"))["cards"][a.card]
    args = card_args(c) + ["--mm-disable", "vision"] + ARM_ARGS[a.serve]
    name = f"rc-{a.run + '-' if a.run else ''}{a.serve}"
    logp = os.path.join(HERE, name + ".log")
    env = dict(os.environ)
    for k, v in sp.BASE_ENV.items():
        env.setdefault(k, v)
    s, _ = sp.try_json("POST", "http://127.0.0.1:1919/router/pause", {"pid": os.getpid()}, timeout=60)
    print(f"router pause: {'ok' if s == 200 else 'not reached'}\nargs {' '.join(args)}", flush=True)
    cmd = ["cmd", "/c", os.path.join(REPO, "bin", "ft.cmd"), "serve", "--model-path", c["brain"], "--served-model-name", "probe",
           "--host", "127.0.0.1", "--port", "1925"] + args
    t0 = time.time(); logf = open(logp, "wb")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, creationflags=0x200)
    rows = []
    try:
        while "ready to serve" not in sp.log_tail(logp, 0)[0]:
            if p.poll() is not None:
                raise RuntimeError(f"server exited ({p.returncode}) during load; see {logp}")
            if time.time() - t0 > 420:
                raise RuntimeError("not ready after 420s")
            time.sleep(3)
        print(f"ready in {time.time() - t0:.0f}s", flush=True)
        text = corpus()
        ctxs = [int(x) for x in a.ctx.split(",")]
        total, done, t1 = len(ctxs) * (len(NAMES) + 1), 0, time.time()
        for ctx in ctxs:
            nch = ctx * 3  # first guess, then rescale on the server's count
            for _ in range(3):
                hay = build(text, nch, ctx)
                got = sp.count_tokens(1925, question(hay, "x" * 120)) or ctx
                if abs(got - ctx) <= ctx // 50:
                    break
                nch = int(nch * ctx / got)
            jobs = [(f"What is the access code for locker {n}? Reply with the code only.", 40, n, code)
                    for n, code in needles(ctx)]
            jobs.append(("Summarize in five sentences what the last document in the pile is about.", 200, "summary", None))
            for q, mt, tag, code in jobs:
                r = sp.chat(1925, question(hay, q), mt)
                ans = r["text"].strip()
                ok = None if code is None else code.replace("-", "") in re.sub(r"[^0-9A-Z]", "", ans.upper())
                row = {"arm": a.serve, "run": a.run, "card": a.card, "ctx": ctx, "prompt_tokens": r["prompt_tokens"], "tag": tag,
                       "code": code, "ok": ok, "answer": ans[:600], "ttft_s": r["ttft_s"], "decode_tps": r["decode_tps"],
                       "trigram_ratio": trigram_ratio(ans) if code is None else None, "when": time.strftime("%Y-%m-%d %H:%M")}
                rows.append(row)
                done += 1
                eta = (time.time() - t1) / done * (total - done) / 60
                mark = "summary" if ok is None else ("OK  " if ok else "MISS")
                print(f"[{done}/{total}] {a.serve} ctx {r['prompt_tokens']} {tag:8s} {mark} {ans[:70]!r} | ETA {eta:.1f} min", flush=True)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
        rows.append({"arm": a.serve, "run": a.run, "error": str(e)[:400]})
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        logf.close()
        with open(OUTF, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="LFM2-24B-A2B-Q4_K_M-fit")
    ap.add_argument("--arms", default="bf16,fp8")
    ap.add_argument("--ctx", default="8000,24000,48000")
    ap.add_argument("--run", default="", help="name for this batch: log names rc-<run>-<arm>, stored in each row")
    ap.add_argument("--serve", choices=sorted(ARM_ARGS), help="internal: run one arm's server")
    a = ap.parse_args()
    if a.serve:
        return serve(a)
    env = dict(os.environ, FT_GUARD_DIR=os.environ.get("FT_GUARD_DIR", r"T:\robot\state\gpu-guard"))
    env.pop("FT_LAUNCHER", None)
    arms = a.arms.split(",")
    for i, arm in enumerate(arms, 1):
        print(f"\n##### arm {i}/{len(arms)}: {arm}", flush=True)
        cmd = ["py", "scripts/gpu-guard.py", "--name", f"rc-{a.run + '-' if a.run else ''}{arm}", "--profile", "debug", "--timeout", "3600", "--",
               "py", "-u", "speedprobe/recall.py", "--serve", arm, "--card", a.card, "--ctx", a.ctx, "--run", a.run]
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for raw in p.stdout:
            print(raw.decode("utf-8", "replace"), end="", flush=True)
        p.wait()
        log = os.path.join(HERE, f"rc-{a.run + '-' if a.run else ''}{arm}.log")
        txt = open(log, encoding="utf-8", errors="replace").read() if os.path.exists(log) else ""
        fault = next((l for l in txt.splitlines() if any(k in l for k in FAULTS)), None)
        if fault:
            print(f"ABORT: GPU fault. Reboot before any GPU work.\n{fault[:220]}", flush=True)
            sys.exit(1)
        time.sleep(20)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
