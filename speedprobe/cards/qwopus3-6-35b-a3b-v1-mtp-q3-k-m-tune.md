# Tune result: class qwen35moe-moe (run on Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf)

Fitted 2026-11-23 02:04 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

**Not a config to stamp.** Flags and the parallel report for every model of this class, measured on the plain config `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` (93.07 tok/s). A fit of such a model applies the kept flags in its as-stamped run.

## What failed / try next / turned off

- **Worked around: not enough VRAM for the KV cache** on some loads. Try: fewer expert slots (`--moe-cache-size 3000`), `--max-running-requests 1`, `--cache-type naive`, 8-bit KV (lossy).
- **Worked around: the server died during load** on 2 run(s) (exit 15). First log: `E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-lockedfetch-0.log`

## Model

- qwen35moe, 41 layers, 256 experts (8 used), file 15.98 GiB (experts 14.64, dense 1.34)
- Expert tensors: {'Q5_K': 2, 'Q3_K': 82, 'Q4_K': 39}
- KV ~20 KiB/token (bf16 estimate): 32k context ~0.625 GiB
- Vision: mmproj-F32.gguf (0.84 GiB)
- MTP: built-in
- Size-check verdict: tight (host need 19.64 GiB text, 20.48 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 86.09 tok/s, decode 93.07 tok/s; minRAM 2.47 GiB, maxVRAM 13.05 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.85 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 85.78 tok/s, decode 92.74 tok/s; minRAM 2.02 GiB, maxVRAM 13.76 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cpu-threads 6` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 87.23 tok/s, decode 93.82 tok/s; minRAM 2.09 GiB, maxVRAM 13.05 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cpu-threads 8` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 85.35 tok/s, decode 92.59 tok/s; minRAM 2.05 GiB, maxVRAM 13.05 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 86.02 tok/s, decode 92.03 tok/s, p5k 87.72 tok/s; minRAM 1.16 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 0` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 74.91 tok/s, decode 82.21 tok/s, p5k 78.21 tok/s; minRAM 2.52 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 1` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 85.86 tok/s, decode 92.83 tok/s, p5k 88.85 tok/s; minRAM 2.41 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 2` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 85.06 tok/s, decode 92.98 tok/s, p5k 88.34 tok/s; minRAM 2.29 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 84.67 tok/s, decode 91.71 tok/s, p5k 86.55 tok/s; minRAM 2.27 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 85.57 tok/s, decode 92.27 tok/s, p5k 88.27 tok/s; minRAM 2.41 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-max-fetch 16` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 86.08 tok/s, decode 93.2 tok/s, p5k 88.0 tok/s; minRAM 2.44 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-lockedfetch-0.log; minRAM 8.71 GiB, maxVRAM 3.13 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0.15` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 71.38 tok/s, decode 79.63 tok/s, p5k 72.94 tok/s; minRAM 2.5 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0.33` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 86.99 tok/s, decode 96.6 tok/s, p5k 91.71 tok/s; minRAM 2.85 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0.33` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 86.76 tok/s, decode 96.52 tok/s, p5k 90.28 tok/s; minRAM 2.9 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 86.89 tok/s, decode 97.76 tok/s, p5k 91.6 tok/s; minRAM 2.82 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 86.46 tok/s, decode 98.05 tok/s, p5k 91.22 tok/s; minRAM 2.79 GiB, maxVRAM 13.66 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-prefill-length 2048` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 85.87 tok/s, decode 92.29 tok/s, p5k 88.77 tok/s; minRAM 2.79 GiB, maxVRAM 13.31 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-prefill-length 4096` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 85.78 tok/s, decode 92.68 tok/s, p5k 88.08 tok/s; minRAM 2.49 GiB, maxVRAM 13.54 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-scope per-layer` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 84.01 tok/s, decode 91.77 tok/s, p5k 87.46 tok/s; minRAM 2.54 GiB, maxVRAM 13.66 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 2 --cuda-graph-max-bs 2` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto', 'FT_GRAPH_MAX_BS': '2'} (decode,c2) | decode_warm 85.1 tok/s, decode 92.87 tok/s, c2 174.21 tok/s; minRAM 2.46 GiB, maxVRAM 13.02 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 4 --cuda-graph-max-bs 4` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto', 'FT_GRAPH_MAX_BS': '4'} (decode,c4) | decode_warm 85.93 tok/s, decode 92.43 tok/s, c4 233.3 tok/s; minRAM 2.55 GiB, maxVRAM 13.05 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 8 --cuda-graph-max-bs 8` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto', 'FT_GRAPH_MAX_BS': '8'} (decode,c8) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-par8.log; minRAM 8.31 GiB, maxVRAM 10.24 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 4 --cuda-graph-max-bs 1` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto', 'FT_GRAPH_MAX_BS': '1'} (decode,c4) | decode_warm 86.22 tok/s, decode 92.9 tok/s, c4 54.3 tok/s; minRAM 2.43 GiB, maxVRAM 13.01 GiB |

## Flags

- `cpu-threads-6` (safe, lossless True): decode_warm 87.23 tok/s, decode 93.82 tok/s; minRAM 2.09 GiB, maxVRAM 13.05 GiB; text identical
- `cpu-threads-8` (safe, lossless True): decode_warm 85.35 tok/s, decode 92.59 tok/s; minRAM 2.05 GiB, maxVRAM 13.05 GiB; text identical
- `fused-combine` (candidate, lossless unknown): not run (candidate)
- `hybrid-max-fetch` (safe, lossless True): `--moe-hybrid-max-fetch 0`: decode_warm 74.91 tok/s, decode 82.21 tok/s, p5k 78.21 tok/s; minRAM 2.52 GiB, maxVRAM 13.66 GiB; decode+total:p5k 80.19 vs 89.85; text differs, no loop (trigram 0.99; numeric entry); worse: decode 82.21 vs 92.03, 5K decode 78.21 vs 87.72 | `--moe-hybrid-max-fetch 1`: decode_warm 85.86 tok/s, decode 92.83 tok/s, p5k 88.85 tok/s; minRAM 2.41 GiB, maxVRAM 13.66 GiB; decode+total:p5k 90.82 vs 89.85; text identical | `--moe-hybrid-max-fetch 2`: decode_warm 85.06 tok/s, decode 92.98 tok/s, p5k 88.34 tok/s; minRAM 2.29 GiB, maxVRAM 13.66 GiB; decode+total:p5k 90.63 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) | `--moe-hybrid-max-fetch 4`: decode_warm 84.67 tok/s, decode 91.71 tok/s, p5k 86.55 tok/s; minRAM 2.27 GiB, maxVRAM 13.66 GiB; decode+total:p5k 89.09 vs 89.85; text differs, no loop (trigram 0.995; numeric entry)
- `locked-max-fetch` (safe, lossless True): `--moe-locked-max-fetch 4`: decode_warm 85.57 tok/s, decode 92.27 tok/s, p5k 88.27 tok/s; minRAM 2.41 GiB, maxVRAM 13.66 GiB; decode+total:p5k 90.25 vs 89.85; text identical | `--moe-locked-max-fetch 16`: decode_warm 86.08 tok/s, decode 93.2 tok/s, p5k 88.0 tok/s; minRAM 2.44 GiB, maxVRAM 13.66 GiB; decode+total:p5k 90.56 vs 89.85; text identical
- `locked-fetch` (safe, lossless True): `--moe-locked-fetch 0`: FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-lockedfetch-0.log; minRAM 8.71 GiB, maxVRAM 3.13 GiB | `--moe-locked-fetch 0.15`: decode_warm 71.38 tok/s, decode 79.63 tok/s, p5k 72.94 tok/s; minRAM 2.5 GiB, maxVRAM 13.66 GiB; decode+total:p5k 76.21 vs 89.85; text differs, no loop (trigram 0.98; numeric entry); worse: decode 79.63 vs 92.03, 5K decode 72.94 vs 87.72 | `--moe-locked-fetch 0.33`: decode_warm 86.99 tok/s, decode 96.6 tok/s, p5k 91.71 tok/s; minRAM 2.85 GiB, maxVRAM 13.66 GiB; decode+total:p5k 94.12 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) | second run | `--moe-locked-fetch 0.33`: decode_warm 86.76 tok/s, decode 96.52 tok/s, p5k 90.28 tok/s; minRAM 2.9 GiB, maxVRAM 13.66 GiB; decode+total:p5k 93.35 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) **kept**
- `bench-profile` (safe, lossless True): `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json`: decode_warm 86.89 tok/s, decode 97.76 tok/s, p5k 91.6 tok/s; minRAM 2.82 GiB, maxVRAM 13.66 GiB; decode+total:p5k 94.63 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) | second run | `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json`: decode_warm 86.46 tok/s, decode 98.05 tok/s, p5k 91.22 tok/s; minRAM 2.79 GiB, maxVRAM 13.66 GiB; decode+total:p5k 94.57 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) **kept**
- `prefill-chunk` (safe, lossless True): `--max-prefill-length 2048`: decode_warm 85.87 tok/s, decode 92.29 tok/s, p5k 88.77 tok/s; minRAM 2.79 GiB, maxVRAM 13.31 GiB; prefill:p5k 1246.3 vs 2130.9; text identical; worse: 5K prefill 1246.3 vs 2130.9 | `--max-prefill-length 4096`: decode_warm 85.78 tok/s, decode 92.68 tok/s, p5k 88.08 tok/s; minRAM 2.49 GiB, maxVRAM 13.54 GiB; prefill:p5k 1598.9 vs 2130.9; text identical; worse: 5K prefill 1598.9 vs 2130.9
- `cache-scope-per-layer` (safe, lossless True): decode_warm 84.01 tok/s, decode 91.77 tok/s, p5k 87.46 tok/s; minRAM 2.54 GiB, maxVRAM 13.66 GiB; TEXT DIFFERS
- `prefill-hit-d2d` (candidate, lossless True): not run (candidate)
- `prefill-no-overlap` (candidate, lossless True): not run (candidate)
- `cache-split-profile` (candidate, lossless True): not run (candidate)
- `online-quant-df11` (candidate, lossless True): not run (candidate)

## Parallel requests

One request decodes at 93.07 tok/s. Best: **4 at once**. Not in the launch line: the context per request is your call. To use N: `--max-running-requests N --cuda-graph-max-bs N` and FT_GRAPH_MAX_BS=N.

| requests | graph bs | extra args | total tok/s | per request tok/s | one request tok/s | KV tokens | max VRAM GiB | min RAM GiB |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 |  | 174.21 | 87.01 86.94 | 92.87 | 87851 | 13.02 | 2.46 |
| 4 | 4 |  | 233.3 | 58.24 58.24 58.24 58.21 | 92.43 | 50123 | 13.05 | 2.55 |
| 8 | 8 |  | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35 |  |  |  | 10.24 | 8.31 |
| 4 | 1 |  | 54.3 | 13.58 13.55 13.58 13.58 | 92.9 | 50123 | 13.01 | 2.43 |

## Notes

- bench profile pinned: `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json`
- parallel stage: hybrid-r80-par8 failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-par8.log
- tune run: flags and parallel report saved to E:\freetoken-021\speedprobe\tune\qwen35moe-moe.json; not a config to stamp
