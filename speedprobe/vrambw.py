"""VRAM bandwidth on this card: read-only (sum) and copy (read+write) over 1 GiB, best of 20, torch events."""
import torch

d = torch.device("cuda")
print(torch.cuda.get_device_name(0), torch.__version__)
n = 2**30 // 2
x = torch.ones(n, dtype=torch.float16, device=d)
y = torch.empty_like(x)
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def best(fn, nbytes, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(reps):
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        t.append(s.elapsed_time(e))
    m = min(t)
    return m, nbytes / (m / 1e3) / 1e9


m, gbs = best(lambda: x.sum(dtype=torch.float32), 2**30)
print(f"read  1 GiB: {m:.3f} ms  {gbs:.0f} GB/s")
m, gbs = best(lambda: y.copy_(x), 2 * 2**30)
print(f"copy  1 GiB: {m:.3f} ms  {gbs:.0f} GB/s (read+write)")
# small-kernel launch floor: an empty-ish op, to size per-kernel overhead
z = torch.zeros(1, device=d)
m, _ = best(lambda: [z.add_(1) for _ in range(1000)], 1)
print(f"1000 tiny eager kernels: {m:.2f} ms -> {m:.3f} us each")
del x, y
# compute ceiling for prefill: fp16 GEMM, prefill-like shapes (tokens x hidden x ffn)
for M, K, N in ((8192, 2048, 6144), (4096, 4096, 4096)):
    a = torch.randn(M, K, dtype=torch.float16, device=d)
    b = torch.randn(K, N, dtype=torch.float16, device=d)
    m, _ = best(lambda: a @ b, 1, reps=10)
    print(f"fp16 GEMM {M}x{K}x{N}: {m:.3f} ms  {2 * M * K * N / (m / 1e3) / 1e12:.1f} TFLOPS")
