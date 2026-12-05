"""ft-coverage: which models on disk can run on FreeToken, and which have a card. Written 2026-11-24 (T:/robot/docs/30).

No GPU. Reads GGUF headers through ft-fit's own inventory() + preflight(), the same as `ft-fit.py --plan-only`.

    py -I scripts/ft-coverage.py [root ...]

- Default roots are ROOTS below (not the Ollama store or E:/ai-hot).
- Hard links and copies (same arch and exact byte size) are grouped into one model. Until 2026-11-27 the key was the size
  to 0.01 GiB, which put Qwythos-9B-v2-MTP (672 bytes smaller) in the 9B Distill-heretic group.
- A fit card counts when its slug matches a file, or its "# Model card: <file>" header names the file.
- A live card counts when an OpenFT card's brain has the same file name.
- 'tight' depends on the free RAM at the moment this runs. It does not mean 'cannot run'.

Writes speedprobe/coverage.json. Changes nothing else.
"""
import glob
import importlib.util
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("ftfit", os.path.join(HERE, "ft-fit.py"))
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)

ROOTS = [r"E:\ai-models\ft-models", r"T:\ai-models\gguf"]
CARDS = os.path.join(REPO, "speedprobe", "cards")
SAVED = r"T:\robot\openft\state\saved.json"
OUT = os.path.join(REPO, "speedprobe", "coverage.json")
EMBED_ARCHS = {"bert", "nomic-bert", "modern-bert", "jina-bert-v2"}


def kind(name: str, arch: str) -> str:
    n = name.lower()
    if "embed" in n or arch in EMBED_ARCHS:
        return "embed"
    if n.startswith("mtp-") or "dflash" in n:
        return "head"
    return "chat"


def main() -> None:
    roots = sys.argv[1:] or ROOTS
    files = []
    for r in roots:
        for p in glob.glob(os.path.join(r, "**", "*.gguf"), recursive=True):
            if "mmproj" in os.path.basename(p).lower() or os.path.getsize(p) < 300 * 2**20:
                continue
            files.append(p)

    cards = {}
    for c in os.listdir(CARDS):
        if c.endswith(".md"):
            with open(os.path.join(CARDS, c), encoding="utf-8", errors="replace") as f:
                text = f.read()
            head = re.search(r"^# Model card: (.+?)\s*$", text, re.M)
            day = re.search(r"Fitted (\d{4}-\d\d-\d\d)", text)
            cards[c[:-3]] = {"file": head.group(1).lower() if head else "", "date": day.group(1) if day else "?",
                             "loaded": "No config loaded" not in text}

    live = {}
    try:
        with open(SAVED, encoding="utf-8") as f:
            for name, c in json.load(f).get("cards", {}).items():
                if isinstance(c, dict) and c.get("brain"):
                    live.setdefault(os.path.basename(c["brain"]).lower(), []).append(f"{name} ({c.get('state')})")
    except (OSError, ValueError):
        pass

    groups: dict = {}
    for p in sorted(files, key=lambda x: os.path.basename(x).lower()):
        b = os.path.basename(p)
        try:
            inv = ft.inventory(p, 16.0, 1.2, 5.0)
            pf = ft.preflight(inv)
        except Exception as e:  # noqa: BLE001
            groups[("?", b)] = {"files": [p], "error": f"{type(e).__name__}: {e}"[:160], "kind": "?"}
            continue
        g = groups.setdefault((inv["arch"], os.path.getsize(p)), {
            "files": [], "arch": inv["arch"], "moe": bool(inv.get("experts")), "gib": round(inv["file_gib"], 2),
            "dense_gib": round(inv["dense_gib"], 2), "verdict": "unsupported" if pf["stop"] else inv["verdict"],
            "kind": kind(b, inv["arch"]), "stop": pf["stop"], "fit_card": None, "live": []})
        g["files"].append(p)
        s = ft.slug(p)
        for cs, c in cards.items():
            # the card's own header names the file it was fitted on; prefer a card that loaded, then the newest
            if (cs == s or c["file"] == b.lower()) and (not g["fit_card"] or (c["loaded"], c["date"]) > (g["fit_card"]["loaded"], g["fit_card"]["date"])):
                g["fit_card"] = {"card": cs, "date": c["date"], "loaded": c["loaded"]}
        g["live"] += [x for x in live.get(b.lower(), []) if x not in g["live"]]

    rows = sorted(groups.values(), key=lambda g: (g["kind"] != "chat", g["kind"], g.get("verdict", ""), g.get("arch", ""), g.get("gib", 0)))
    for g in rows:
        name = os.path.basename(g["files"][0])[:58]
        if "error" in g:
            print(f"ERR   {name}  {g['error']}")
            continue
        fc = g["fit_card"]
        card = "-" if not fc else (fc["date"][5:] if fc["loaded"] else "FAILED")
        print(f"{g['kind']:5} {g['verdict']:12} {'MoE' if g['moe'] else 'dns'} {g['arch']:10} {g['gib']:6.2f}G  fit {card:6}  "
              f"live {'Y' if g['live'] else '-'}  x{len(g['files'])}  {name}")

    chat = [g for g in rows if g["kind"] == "chat" and "error" not in g]
    ok = [g for g in chat if g["fit_card"] and g["fit_card"]["loaded"]]
    failed = [g for g in chat if g["fit_card"] and not g["fit_card"]["loaded"]]
    nofit = [g for g in chat if g["verdict"] == "no-fit"]
    unsup = [g for g in chat if g["verdict"] == "unsupported"]
    never = [g for g in chat if not g["fit_card"] and g not in nofit and g not in unsup]
    print(f"\n{len(files)} files = {len(rows)} models; chat {len(chat)}: fit card loaded {len(ok)}, card failed {len(failed)}, "
          f"never fitted {len(never)}, no-fit {len(nofit)}, unsupported {len(unsup)}; live cards on {sum(1 for g in chat if g['live'])}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"at": time.strftime("%Y-%m-%d %H:%M"), "roots": roots, "models": rows}, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
