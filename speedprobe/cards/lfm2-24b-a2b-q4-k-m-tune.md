# Tune result: class lfm2moe-moe (run on LFM2-24B-A2B-Q4_K_M.gguf)

Fitted 2026-11-23 02:39 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

**Not a config to stamp.** Flags and the parallel report for every model of this class, measured on the plain config `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` (139.16 tok/s). A fit of such a model applies the kept flags in its as-stamped run.

## What failed / try next / turned off

- **Worked around: the server died during load** on 1 run(s) (exit 15). First log: `E:\freetoken-021\speedprobe\fit-lfm2-24b-a2b-q4-k-m-hybrid-r90-lockedfetch-0.log`

## Model

- lfm2moe, 40 layers, 64 experts (4 used), file 13.42 GiB (experts 12.89, dense 0.53)
- Expert tensors: {'Q6_K': 18, 'Q4_K': 96}
- KV ~20 KiB/token (bf16 estimate): 32k context ~0.625 GiB
- Vision: none
- MTP: none on disk
- Size-check verdict: hybrid (host need 17.89 GiB text, 17.89 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 95.45 tok/s, decode 111.29 tok/s; minRAM 4.79 GiB, maxVRAM 14.02 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.85 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 103.15 tok/s, decode 128.85 tok/s; minRAM 4.73 GiB, maxVRAM 14.77 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 106.02 tok/s, decode 139.16 tok/s; minRAM 4.83 GiB, maxVRAM 15.51 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cpu-threads 6` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 110.19 tok/s, decode 135.91 tok/s; minRAM 3.93 GiB, maxVRAM 15.5 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cpu-threads 8` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 106.57 tok/s, decode 139.12 tok/s; minRAM 4.25 GiB, maxVRAM 15.5 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 107.48 tok/s, decode 139.66 tok/s, p5k 117.49 tok/s; minRAM 3.9 GiB, maxVRAM 15.63 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 0` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 85.73 tok/s, decode 101.81 tok/s, p5k 98.53 tok/s; minRAM 4.43 GiB, maxVRAM 15.65 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 1` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 106.75 tok/s, decode 138.97 tok/s, p5k 119.08 tok/s; minRAM 4.36 GiB, maxVRAM 15.65 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 2` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 109.04 tok/s, decode 142.05 tok/s, p5k 133.84 tok/s; minRAM 4.43 GiB, maxVRAM 15.65 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 107.94 tok/s, decode 138.89 tok/s, p5k 123.45 tok/s; minRAM 4.47 GiB, maxVRAM 15.65 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 2` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 111.61 tok/s, decode 140.44 tok/s, p5k 133.63 tok/s; minRAM 5.4 GiB, maxVRAM 15.64 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 108.05 tok/s, decode 138.79 tok/s, p5k 132.63 tok/s; minRAM 4.44 GiB, maxVRAM 15.59 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-max-fetch 16` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 106.39 tok/s, decode 138.24 tok/s, p5k 131.22 tok/s; minRAM 4.24 GiB, maxVRAM 15.59 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 107.71 tok/s, decode 138.5 tok/s, p5k 132.22 tok/s; minRAM 4.41 GiB, maxVRAM 15.59 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-lfm2-24b-a2b-q4-k-m-hybrid-r90-lockedfetch-0.log; minRAM 10.32 GiB, maxVRAM 2.38 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0.15` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 41.4 tok/s, decode 41.7 tok/s, p5k 41.44 tok/s; minRAM 5.5 GiB, maxVRAM 15.64 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-locked-fetch 0.33` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 82.09 tok/s, decode 108.12 tok/s, p5k 94.61 tok/s; minRAM 5.53 GiB, maxVRAM 15.64 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 79.67 tok/s, decode 105.08 tok/s, p5k 90.99 tok/s; minRAM 4.18 GiB, maxVRAM 15.65 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-prefill-length 2048` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 105.95 tok/s, decode 139.43 tok/s, p5k 129.11 tok/s; minRAM 4.61 GiB, maxVRAM 15.59 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-prefill-length 4096` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 106.79 tok/s, decode 139.48 tok/s, p5k 121.9 tok/s; minRAM 4.38 GiB, maxVRAM 15.65 GiB |
| 6-flag | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-scope per-layer` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 99.99 tok/s, decode 122.78 tok/s, p5k 120.35 tok/s; minRAM 4.33 GiB, maxVRAM 15.65 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 2 --cuda-graph-max-bs 2` {'FREETOKEN_DESKTOP_RESERVE_GB': '1', 'FT_GRAPH_MAX_BS': '2'} (decode,c2) | decode_warm 108.99 tok/s, decode 139.35 tok/s, c2 242.04 tok/s; minRAM 4.65 GiB, maxVRAM 15.55 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 4 --cuda-graph-max-bs 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1', 'FT_GRAPH_MAX_BS': '4'} (decode,c4) | decode_warm 109.03 tok/s, decode 138.36 tok/s, c4 314.93 tok/s; minRAM 4.67 GiB, maxVRAM 15.51 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 8 --cuda-graph-max-bs 8` {'FREETOKEN_DESKTOP_RESERVE_GB': '1', 'FT_GRAPH_MAX_BS': '8'} (decode,c8) | decode_warm 105.2 tok/s, decode 138.82 tok/s, c8 356.93 tok/s; minRAM 4.69 GiB, maxVRAM 15.53 GiB |
| 6p-parallel | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --max-running-requests 4 --cuda-graph-max-bs 1` {'FREETOKEN_DESKTOP_RESERVE_GB': '1', 'FT_GRAPH_MAX_BS': '1'} (decode,c4) | decode_warm 107.88 tok/s, decode 139.36 tok/s, c4 90.94 tok/s; minRAM 4.73 GiB, maxVRAM 15.49 GiB |

## Flags

- `cpu-threads-6` (safe, lossless True): decode_warm 110.19 tok/s, decode 135.91 tok/s; minRAM 3.93 GiB, maxVRAM 15.5 GiB; text identical
- `cpu-threads-8` (safe, lossless True): decode_warm 106.57 tok/s, decode 139.12 tok/s; minRAM 4.25 GiB, maxVRAM 15.5 GiB; text identical
- `fused-combine` (candidate, lossless unknown): not run (candidate)
- `hybrid-max-fetch` (safe, lossless True): `--moe-hybrid-max-fetch 0`: decode_warm 85.73 tok/s, decode 101.81 tok/s, p5k 98.53 tok/s; minRAM 4.43 GiB, maxVRAM 15.65 GiB; decode+total:p5k 100.16 vs 128.1; text differs, no loop (trigram 0.977; numeric entry); worse: decode 101.81 vs 139.66, 5K decode 98.53 vs 117.49 | `--moe-hybrid-max-fetch 1`: decode_warm 106.75 tok/s, decode 138.97 tok/s, p5k 119.08 tok/s; minRAM 4.36 GiB, maxVRAM 15.65 GiB; decode+total:p5k 128.64 vs 128.1; text identical | `--moe-hybrid-max-fetch 2`: decode_warm 109.04 tok/s, decode 142.05 tok/s, p5k 133.84 tok/s; minRAM 4.43 GiB, maxVRAM 15.65 GiB; decode+total:p5k 137.88 vs 128.1; text differs, no loop (trigram 0.972; numeric entry) | `--moe-hybrid-max-fetch 4`: decode_warm 107.94 tok/s, decode 138.89 tok/s, p5k 123.45 tok/s; minRAM 4.47 GiB, maxVRAM 15.65 GiB; decode+total:p5k 130.94 vs 128.1; text differs, no loop (trigram 0.977; numeric entry) | second run | `--moe-hybrid-max-fetch 2`: decode_warm 111.61 tok/s, decode 140.44 tok/s, p5k 133.63 tok/s; minRAM 5.4 GiB, maxVRAM 15.64 GiB; decode+total:p5k 136.99 vs 128.1; text differs, no loop (trigram 0.972; numeric entry) **kept**
- `locked-max-fetch` (safe, lossless True): `--moe-locked-max-fetch 4`: decode_warm 108.05 tok/s, decode 138.79 tok/s, p5k 132.63 tok/s; minRAM 4.44 GiB, maxVRAM 15.59 GiB; decode+total:p5k 135.68 vs 128.1; text identical | `--moe-locked-max-fetch 16`: decode_warm 106.39 tok/s, decode 138.24 tok/s, p5k 131.22 tok/s; minRAM 4.24 GiB, maxVRAM 15.59 GiB; decode+total:p5k 134.68 vs 128.1; text differs, no loop (trigram 0.985; numeric entry) | second run | `--moe-locked-max-fetch 4`: decode_warm 107.71 tok/s, decode 138.5 tok/s, p5k 132.22 tok/s; minRAM 4.41 GiB, maxVRAM 15.59 GiB; decode+total:p5k 135.32 vs 128.1; text identical **kept**
- `locked-fetch` (safe, lossless True): `--moe-locked-fetch 0`: FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-lfm2-24b-a2b-q4-k-m-hybrid-r90-lockedfetch-0.log; minRAM 10.32 GiB, maxVRAM 2.38 GiB | `--moe-locked-fetch 0.15`: decode_warm 41.4 tok/s, decode 41.7 tok/s, p5k 41.44 tok/s; minRAM 5.5 GiB, maxVRAM 15.64 GiB; decode+total:p5k 41.57 vs 128.1; text differs, no loop (trigram 0.998; numeric entry); worse: decode 41.7 vs 139.66, 5K decode 41.44 vs 117.49 | `--moe-locked-fetch 0.33`: decode_warm 82.09 tok/s, decode 108.12 tok/s, p5k 94.61 tok/s; minRAM 5.53 GiB, maxVRAM 15.64 GiB; decode+total:p5k 101.14 vs 128.1; text differs, no loop (trigram 0.995; numeric entry); worse: decode 108.12 vs 139.66, 5K decode 94.61 vs 117.49
- `bench-profile` (safe, lossless True): `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json`: decode_warm 79.67 tok/s, decode 105.08 tok/s, p5k 90.99 tok/s; minRAM 4.18 GiB, maxVRAM 15.65 GiB; decode+total:p5k 97.78 vs 128.1; text differs, no loop (trigram 0.995; numeric entry); worse: decode 105.08 vs 139.66, 5K decode 90.99 vs 117.49
- `prefill-chunk` (safe, lossless True): `--max-prefill-length 2048`: decode_warm 105.95 tok/s, decode 139.43 tok/s, p5k 129.11 tok/s; minRAM 4.61 GiB, maxVRAM 15.59 GiB; prefill:p5k 1516.6 vs 2272.4; text identical; worse: 5K prefill 1516.6 vs 2272.4 | `--max-prefill-length 4096`: decode_warm 106.79 tok/s, decode 139.48 tok/s, p5k 121.9 tok/s; minRAM 4.38 GiB, maxVRAM 15.65 GiB; prefill:p5k 1820.9 vs 2272.4; text identical; worse: 5K prefill 1820.9 vs 2272.4
- `cache-scope-per-layer` (safe, lossless True): decode_warm 99.99 tok/s, decode 122.78 tok/s, p5k 120.35 tok/s; minRAM 4.33 GiB, maxVRAM 15.65 GiB; TEXT DIFFERS; worse: decode 122.78 vs 139.66
- `prefill-hit-d2d` (candidate, lossless True): not run (candidate)
- `prefill-no-overlap` (candidate, lossless True): not run (candidate)
- `cache-split-profile` (candidate, lossless True): not run (candidate)
- `online-quant-df11` (candidate, lossless True): not run (candidate)

## Parallel requests

One request decodes at 139.16 tok/s. Best: **8 at once**. Not in the launch line: the context per request is your call. To use N: `--max-running-requests N --cuda-graph-max-bs N` and FT_GRAPH_MAX_BS=N.

| requests | graph bs | extra args | total tok/s | per request tok/s | one request tok/s | KV tokens | max VRAM GiB | min RAM GiB |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 |  | 242.04 | 120.79 120.88 | 139.35 | 65621 | 15.55 | 4.65 |
| 4 | 4 |  | 314.93 | 78.62 78.62 78.58 78.62 | 138.36 | 65755 | 15.51 | 4.67 |
| 8 | 8 |  | 356.93 | 44.55 44.53 44.55 44.55 44.55 44.55 44.55 44.55 | 138.82 | 65744 | 15.53 | 4.69 |
| 4 | 1 |  | 90.94 | 22.69 22.75 22.75 22.75 | 139.36 | 65755 | 15.49 | 4.73 |

## Notes

- bench profile pinned: `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json`
- tune run: flags and parallel report saved to E:\freetoken-021\speedprobe\tune\lfm2moe-moe.json; not a config to stamp
