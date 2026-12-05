"""Helper for fit-batch-1127.sh (T:/robot/docs/30 step 2). Prints whitelisted fields only: never args, env, notes or logs.

    py -I fit-batch-res.py pre <model.gguf> [tag]   ->  name|card|class|ctx
        name  = the tag, or ft-fit's own slug of the file (the card is speedprobe/cards/<name>.md)
        card  = none; same (that card was fitted on a file of this name); clash:<file> (it names another file, which can
                be a hard link under another name: give this model a --tag); missing (no such model file)
        class = ft-fit's tune class (speedprobe/tune/<class>.json)
        ctx   = 65536, or the model's own max context when that is lower
    py -I fit-batch-res.py post <result.json> <ft-fit exit code>   ->  outcome|resets|numbers
        outcome = OK (a config loaded), NOCONFIG (none did), STOPPED (2 GPU resets ended the fit), SIZE (the size check or
                  pre-flight stopped it before any run), PLAN (--plan-only), CRASH (non-zero exit, or no result file)
"""
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CARDS = os.path.join(HERE, "cards")


def ftfit():
    spec = importlib.util.spec_from_file_location("ftfit", os.path.join(os.path.dirname(HERE), "scripts", "ft-fit.py"))
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    return ft


def pre(path: str, tag: str) -> str:
    ft = ftfit()
    name = tag or ft.slug(path)
    if not os.path.isfile(path):
        return f"{name}|missing|?|0"
    card = "none"
    cp = os.path.join(CARDS, name + ".md")
    if os.path.isfile(cp):
        with open(cp, encoding="utf-8", errors="replace") as f:
            m = re.search(r"^# Model card: (.+?)\s*$", f.read(), re.M)
        other = m.group(1) if m else "?"
        card = "same" if other.lower() == os.path.basename(path).lower() else "clash:" + other
    try:
        inv = ft.inventory(path, 16.0, 1.2, 5.0)
    except Exception as e:  # noqa: BLE001  ft-fit itself reports it
        return f"{name}|{card}|? ({type(e).__name__})|65536"
    cl = inv.get("context_length") or 0
    ctx = min(65536, cl // 1024 * 1024) if cl else 65536
    return f"{name}|{card}|{ft.model_class(inv)}|{ctx}"


def post(rp: str, rc: str) -> str:
    try:
        with open(rp, encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, ValueError):
        return f"CRASH|0|no result file (ft-fit exit {rc})"
    resets = int(r.get("gpu_resets") or 0)
    if r.get("plan_only"):
        inv = r.get("inv") or {}
        stop = "; ".join((inv.get("preflight") or {}).get("stop") or [])
        return (f"PLAN|0|verdict {r.get('verdict')}, {inv.get('file_gib')} GiB, max ctx {inv.get('context_length')}"
                + (f", PRE-FLIGHT STOP: {stop[:200]}" if stop else ""))
    if rc != "0":
        out = "CRASH"
    elif resets >= 2:  # GPU_RESET_STOP in ft-fit.py: the card says STOPPED and ok is false
        out = "STOPPED"
    elif r.get("ok"):
        out = "OK"
    elif not r.get("runs"):
        out = "SIZE"
    else:
        out = "NOCONFIG"
    nums = [f"verdict {r.get('verdict')}", f"{r.get('runs')} runs"]
    if r.get("ok"):
        nums += [f"decode {r.get('tps')} tok/s", f"p5k {r.get('p5k_tps')}", f"stamped run ok {r.get('confirm_ok')}",
                 f"ctx {str(r.get('ctx_verdict'))[:60]}", f"minRAM {r.get('min_ram_gib')} GiB", f"maxVRAM {r.get('max_vram_gib')} GiB"]
    if resets:
        nums.append(f"{resets} GPU reset(s)")
    if rc != "0":
        nums.append(f"ft-fit exit {rc}")
    return f"{out}|{resets}|" + ", ".join(nums)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "pre":
        print(pre(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""))
    elif len(sys.argv) == 4 and sys.argv[1] == "post":
        print(post(sys.argv[2], sys.argv[3]))
    else:
        sys.exit(__doc__)
