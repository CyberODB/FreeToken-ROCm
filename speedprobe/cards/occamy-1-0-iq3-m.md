# Model card: occamy-1.0-IQ3_M.gguf

Fitted 2026-11-15 06:25 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

**No config loaded.**

## What failed / try next / turned off

- **Failed: nothing loaded.** Last error: available RAM 0.52 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.
- **Failed: host RAM ran low** (the guard stopped a run). Try: close other apps, turn off vision (`--mm-disable vision`), `--max-running-requests 1`.

## Model

- qwen35moe, 40 layers, 256 experts (8 used), file 14.37 GiB (experts 13.06, dense 1.31)
- Expert tensors: {'Q4_K': 5, 'IQ3_S': 115}
- KV ~20 KiB/token (bf16 estimate): 32k context ~0.625 GiB
- Vision: mmproj-occamy-1.0-F16.gguf (0.84 GiB)
- MTP: mtp-Qwen3.6-35B-A3B-Q4_0.gguf
- Size-check verdict: tight (host need 18.06 GiB text, 18.89 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80` (decode) | FAIL: available RAM 0.52 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.; minRAM 0.52 GiB, maxVRAM 15.29 GiB |

## Notes

- hybrid at ratio 0.80 failed: available RAM 0.52 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.
- MoE squeeze skipped: host RAM ran out (the guard stopped a run), and the squeeze steps only free VRAM
- no config loaded; see the errors above
