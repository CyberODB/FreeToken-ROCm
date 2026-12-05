# Tune result: class gemma4-dense (run on gemma-4-12B-coder-fable5-composer2.5-v1-GGUF-Q4_K_M.gguf)

Fitted 2026-11-14 20:58 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

**Not a config to stamp.** Flags and the parallel report for every model of this class, measured on the plain config `--memory-ratio 0.90` (57.53 tok/s). A fit of such a model applies the kept flags in its as-stamped run.

## Model

- gemma4, 48 layers, None experts (None used), file 6.86 GiB (experts 0.0, dense 6.86)
- Expert tensors: {}
- KV ~656 KiB/token (bf16 estimate): 32k context ~20.5 GiB
- Vision: none
- MTP: none on disk
- Size-check verdict: fused (host need 5.0 GiB text, 5.0 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-dense | `--memory-ratio 0.90` (decode) | decode_warm 57.18 tok/s, decode 57.53 tok/s; minRAM 6.47 GiB, maxVRAM 14.08 GiB |
| 6-flag | `--memory-ratio 0.90` (decode,p5k) | FAIL: timed out; minRAM 4.85 GiB, maxVRAM 14.73 GiB |
| 6p-parallel | `--memory-ratio 0.90 --max-running-requests 2 --cuda-graph-max-bs 2` {'FT_GRAPH_MAX_BS': '2'} (decode,c2) | decode_warm 57.03 tok/s, decode 57.2 tok/s, c2 106.42 tok/s; minRAM 5.23 GiB, maxVRAM 15.31 GiB |
| 6p-parallel | `--memory-ratio 0.90 --max-running-requests 4 --cuda-graph-max-bs 4` {'FT_GRAPH_MAX_BS': '4'} (decode,c4) | decode_warm 57.15 tok/s, decode 57.21 tok/s, c4 139.64 tok/s; minRAM 3.95 GiB, maxVRAM 13.99 GiB |
| 6p-parallel | `--memory-ratio 0.90 --max-running-requests 8 --cuda-graph-max-bs 8` {'FT_GRAPH_MAX_BS': '8'} (decode,c8) | decode_warm 55.08 tok/s, decode 55.26 tok/s, c8 150.21 tok/s; minRAM 3.7 GiB, maxVRAM 15.48 GiB |
| 6p-parallel | `--memory-ratio 0.90 --max-running-requests 4 --cuda-graph-max-bs 1` {'FT_GRAPH_MAX_BS': '1'} (decode,c4) | decode_warm 57.24 tok/s, decode 57.37 tok/s, c4 53.85 tok/s; minRAM 4.0 GiB, maxVRAM 13.83 GiB |

## Flags

- `cpu-threads-6` (safe, lossless True): not run (MoE-only flag; dense model)
- `cpu-threads-8` (safe, lossless True): not run (MoE-only flag; dense model)
- `fused-combine` (candidate, lossless unknown): not run (candidate)
- `hybrid-max-fetch` (safe, lossless True): not run (MoE-only flag; dense model)
- `locked-max-fetch` (safe, lossless True): not run (MoE-only flag; dense model)
- `prefill-chunk` (safe, lossless True): not run (the plain reference with tests decode,p5k failed: timed out)
- `cache-scope-per-layer` (safe, lossless True): not run (MoE-only flag; dense model)
- `prefill-hit-d2d` (candidate, lossless True): not run (MoE-only flag; dense model)
- `prefill-no-overlap` (candidate, lossless True): not run (MoE-only flag; dense model)
- `cache-split-profile` (candidate, lossless True): not run (MoE-only flag; dense model)
- `online-quant-df11` (candidate, lossless True): not run (candidate)

## Parallel requests

One request decodes at 57.53 tok/s. Best: **8 at once**. Not in the launch line: the context per request is your call. To use N: `--max-running-requests N --cuda-graph-max-bs N` and FT_GRAPH_MAX_BS=N.

| requests | graph bs | extra args | total tok/s | per request tok/s | one request tok/s | KV tokens | max VRAM GiB | min RAM GiB |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 |  | 106.42 | 53.11 53.12 | 57.2 | 68121 | 15.31 | 5.23 |
| 4 | 4 |  | 139.64 | 34.92 34.84 34.92 34.92 | 57.21 | 50563 | 13.99 | 3.95 |
| 8 | 8 |  | 150.21 | 18.79 18.74 18.79 18.79 18.79 18.79 18.79 18.79 | 55.26 | 15446 | 15.48 | 3.7 |
| 4 | 1 |  | 53.85 | 13.47 13.47 13.44 13.47 | 57.37 | 50563 | 13.83 | 4.0 |

## Notes

- tune run: flags and parallel report saved to E:\freetoken-021\speedprobe\tune\gemma4-dense.json; not a config to stamp
