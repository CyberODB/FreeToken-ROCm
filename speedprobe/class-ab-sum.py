"""Summary for class-ab-1124.sh (T:/robot/docs/30 step 1): each arm against the live card, pair by pair, from results.jsonl.

Verdict, the 11-23 A/B rule made two-sided:
- HELPS: mean decode >= +2%, up in >= 3 of 4 pairs, and mean p5k decode >= -2%.
- HURTS: down in >= 3 of 4 pairs and a mean of <= -2% decode, or <= -5% p5k decode or p5k prefill. Those two get a
  looser bar because their reps spread more: the 4 live reps of the 11-23 Coder A/B (bp-clive-*) spread 5.0% on decode,
  14.1% on p5k decode and 11.5% on p5k prefill ((max-min)/mean).
- MIXED: HELPS on decode, but something else HURTS.
- Anything else: no clear difference.
It also prints the lowest trigram ratio of the arm (low = repeats) and how many texts match live-1's. A match shows the
flag did not change the output, not that it did nothing. The load lines in results.jsonl can't show that either: the
fetch line is cut short and reads the same with and without the flags (checked 11-26).
Runs that started under the free-RAM bar (UNDER-BAR in class-ab-1124.log) are marked; rerun them before trusting it.
Prints speeds, ratios and text matches only, never args or env.
"""
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
r = {}
with open(os.path.join(HERE, "results.jsonl"), encoding="utf-8") as f:
    for line in f:
        try:
            j = json.loads(line)
        except ValueError:
            continue
        if str(j.get("name", "")).startswith("cab-"):
            r[j["name"]] = j  # a rerun replaces the older record
low = set()
log = os.path.join(HERE, "class-ab-1124.log")
if os.path.exists(log):
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"##### \[\d+/\d+\] (cab-\S+) .*UNDER-BAR", line)
            if m:
                low.add(m.group(1))


def get(name, test, key="decode_tps"):
    return ((r.get(name, {}).get("tests") or {}).get(test) or {}).get(key)


def pct(a, b):
    return 100 * (b / a - 1)


def mean(xs):
    return f"{st.mean(xs):.1f}" if xs else "-"


ref_text = get("cab-live-1", "decode", "text")
live_same = sum(1 for i in range(1, 5) if ref_text and get(f"cab-live-{i}", "decode", "text") == ref_text)
print(f"live decode texts equal to live-1: {live_same}/4 (below 4, the text check says little)")
for arm in ("lf", "bp", "both"):
    print(f"== {arm} vs live")
    dl, da, pl, pa, fl, fa, tri = [], [], [], [], [], [], []
    up = down = pdown = fdown = same = 0
    for i in range(1, 5):
        L, A = f"cab-live-{i}", f"cab-{arm}-{i}"
        a, b = get(L, "decode"), get(A, "decode")
        x, y = get(L, "p5k"), get(A, "p5k")
        u, w = get(L, "p5k", "prefill_tps"), get(A, "p5k", "prefill_tps")
        text = get(A, "decode", "text")
        same += bool(text and text == ref_text)
        tri += [t for t in (get(A, "decode", "trigram_ratio"), get(A, "p5k", "trigram_ratio")) if t is not None]
        mark = " UNDER-BAR" if {L, A} & low else ""
        print(f"  {i}: decode {a} -> {b} | p5k {x} -> {y} | p5k prefill {u} -> {w} | "
              f"{'text = live-1' if text and text == ref_text else 'text differs'}{mark}")
        if a and b:
            dl.append(a); da.append(b); up += b > a; down += b < a
        if x and y:
            pl.append(x); pa.append(y); pdown += y < x
        if u and w:
            fl.append(u); fa.append(w); fdown += w < u
    if min(len(dl), len(pl), len(fl)) < 4:
        print(f"  verdict: incomplete (pairs: decode {len(dl)}/4, p5k {len(pl)}/4, p5k prefill {len(fl)}/4)")
        continue
    md = pct(st.mean(dl), st.mean(da))
    mp = pct(st.mean(pl), st.mean(pa))
    mf = pct(st.mean(fl), st.mean(fa))
    hurt = [k for k, bad in (("decode", md <= -2 and down >= 3), ("p5k", mp <= -5 and pdown >= 3),
                             ("prefill", mf <= -5 and fdown >= 3)) if bad]
    helps = md >= 2 and up >= 3 and mp >= -2
    if hurt and helps:
        verdict = "MIXED (decode up; down: " + ", ".join(hurt) + ")"
    elif hurt:
        verdict = "HURTS (" + ", ".join(hurt) + ")"
    elif helps:
        verdict = "HELPS"
    else:
        verdict = "no clear difference"
    n_low = sum(1 for n in low if n.startswith((f"cab-{arm}-", "cab-live-")))
    tri_s = f"{min(tri):.3f}" if tri else "-"
    print(f"  mean decode {mean(dl)} -> {mean(da)} ({md:+.1f}%), up {up}/4 | p5k {mean(pl)} -> {mean(pa)} ({mp:+.1f}%) | "
          f"p5k prefill {mean(fl)} -> {mean(fa)} ({mf:+.1f}%) | min trigram {tri_s} | text = live {same}/4")
    print(f"  verdict: {verdict}"
          + (f" ({n_low} run(s) under the RAM bar: rerun before trusting this)" if n_low else ""))
