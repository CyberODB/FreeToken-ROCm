"""2026-11-23 host-gap instrumentation (item 4). Writes side copies <file>.edit-hostgap-20261123; never touches live files.
GPU: FT_HOSTGAP_MARKS=1 (with FREETOKEN_GRAPH_STAMPS) splits the MTP "host gap" into labelled out-of-graph stamps.
CPU: FT_HOSTGAP_CPU=N logs median ms of each normal_loop piece every N verify iterations (perf_counter only, no syncs)."""
import sys
from pathlib import Path

ROOT = Path(r"E:\freetoken-021\python\freetoken")
TAG = ".edit-hostgap-20261123"


def patch(rel, reps):
    p = ROOT / rel
    t = p.read_text(encoding="utf-8")
    for old, new in reps:
        n = t.count(old)
        if n != 1:
            sys.exit(f"{rel}: expected 1 match, found {n}: {old[:70]!r}")
        t = t.replace(old, new)
    out = p.with_name(p.name + TAG)
    out.write_text(t, encoding="utf-8", newline="\r\n")
    print("wrote", out)


patch("engine/graph.py", [(
    '                        stamps.stamp("host gap")\n',
    '                        # FT_HOSTGAP_MARKS 2026-11-23: the MTP draft extend graph gets its own label\n'
    '                        stamps.stamp("gap before draft graph" if self.ctx_override.get("hide_target_state") and graph_stamps_marks() else "host gap")\n',
), (
    "class GraphRunner",
    "def graph_stamps_marks() -> bool:\n"
    "    from freetoken.kernel.graph_stamps import MARKS\n"
    "    return MARKS\n\n\n"
    "class GraphRunner",
)])

patch("kernel/graph_stamps.py", [(
    '    def _report(self) -> None:\n',
    '    def mark(self, phase: str) -> None:\n'
    '        """Out-of-graph stamp (FT_HOSTGAP_MARKS=1, 2026-11-23): GPU time since the previous stamp goes to ``phase``."""\n'
    '        if MARKS and not torch.cuda.is_current_stream_capturing():\n'
    '            self._launch(self._slot(phase, -1))\n\n'
    '    def _report(self) -> None:\n',
), (
    'FINE = EVERY > 0 and os.environ.get("FREETOKEN_GRAPH_STAMPS_FINE") == "1"\n',
    'FINE = EVERY > 0 and os.environ.get("FREETOKEN_GRAPH_STAMPS_FINE") == "1"\n'
    'MARKS = EVERY > 0 and os.environ.get("FT_HOSTGAP_MARKS") == "1"\n',
)])

patch("spec/runner.py", [(
    '        self.proposer.post_verify(batch, out, emitted)\n',
    '        self.proposer.post_verify(batch, out, emitted)\n'
    '        if stamps is not None:\n'
    '            stamps.mark("post_verify tail (outside graph)")\n',
), (
    '        rows = make_device_tensor([r.table_idx for r in reqs], torch.int64, self.device)\n',
    '        from freetoken.kernel import graph_stamps\n\n'
    '        stamps = graph_stamps.get()\n'
    '        if stamps is not None:\n'
    '            stamps.mark("scheduler loop (GPU idle?)")\n'
    '        rows = make_device_tensor([r.table_idx for r in reqs], torch.int64, self.device)\n',
), (
    '        token_pool[rows.unsqueeze(1), cols] = self._proposal.draft_token_ids.to(token_pool.dtype)\n',
    '        token_pool[rows.unsqueeze(1), cols] = self._proposal.draft_token_ids.to(token_pool.dtype)\n'
    '        if stamps is not None:\n'
    '            stamps.mark("chain draft + scatter")\n',
)])

patch("scheduler/scheduler.py", [(
    'Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]\n',
    'Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]\n\n'
    '# FT_HOSTGAP_CPU=N (2026-11-23): median ms per normal_loop piece every N verify iterations\n'
    '_HG_EVERY = int(os.environ.get("FT_HOSTGAP_CPU", "0") or 0)\n'
    '_HG_SKIP = 24\n'
    '_hg_rows: list = []\n'
    '_hg_seen = [0]\n\n\n'
    'def _hg_record(c, sync_s) -> None:\n'
    '    _hg_seen[0] += 1\n'
    '    if _hg_seen[0] <= _HG_SKIP:\n'
    '        return\n'
    '    msgs, sched, fwd, proc, acks = (c[i + 1] - c[i] for i in range(5))\n'
    '    _hg_rows.append((msgs, sched, fwd, sync_s, proc - sync_s, acks, c[5] - c[0] - sync_s))\n'
    '    if len(_hg_rows) >= _HG_EVERY:\n'
    '        names = ("msgs", "schedule+prepare", "forward enqueue", "sync wait", "drain", "abort acks", "CPU busy total")\n'
    '        med = [sorted(col)[len(col) // 2] * 1000 for col in zip(*_hg_rows)]\n'
    '        logger.info("[hostgap-cpu] %d verify steps, median ms: %s" % (len(_hg_rows), ", ".join(f"{n} {m:.2f}" for n, m in zip(names, med))))\n'
    '        _hg_rows.clear()\n',
), (
    '        copy_done.synchronize()\n'
    '        # tokens are on the host from here',
    '        _s0 = time.perf_counter()\n'
    '        copy_done.synchronize()\n'
    '        self._hg_sync = time.perf_counter() - _s0\n'
    '        # tokens are on the host from here',
), (
    '    def normal_loop(self) -> None:\n'
    '        blocking = not (\n',
    '    def normal_loop(self) -> None:\n'
    '        c0 = time.perf_counter()\n'
    '        blocking = not (\n',
), (
    '        ):\n'
    '            self._execute_pending_rebuild()\n'
    '        self._check_pending_flush()\n\n'
    '        forward_input = self._schedule_next_batch()\n'
    '        ongoing_data = None\n'
    '        if forward_input is not None:\n'
    '            # already inside engine_stream_ctx (run_forever); restore on the engine stream\n'
    '            self._restore_linear_states(forward_input.batch)\n'
    '            ongoing_data = (forward_input, self._forward(forward_input))\n\n'
    '        self._process_last_data(ongoing_data)\n'
    '        self._flush_abort_acks()\n',
    '        ):\n'
    '            self._execute_pending_rebuild()\n'
    '        self._check_pending_flush()\n\n'
    '        c1 = time.perf_counter()\n'
    '        forward_input = self._schedule_next_batch()\n'
    '        c2 = time.perf_counter()\n'
    '        ongoing_data = None\n'
    '        if forward_input is not None:\n'
    '            # already inside engine_stream_ctx (run_forever); restore on the engine stream\n'
    '            self._restore_linear_states(forward_input.batch)\n'
    '            ongoing_data = (forward_input, self._forward(forward_input))\n'
    '        c3 = time.perf_counter()\n'
    '        self._hg_sync = 0.0\n\n'
    '        self._process_last_data(ongoing_data)\n'
    '        c4 = time.perf_counter()\n'
    '        self._flush_abort_acks()\n'
    '        if _HG_EVERY > 0 and forward_input is not None and forward_input.batch.phase == "verify":\n'
    '            _hg_record((c0, c1, c2, c3, c4, time.perf_counter()), self._hg_sync)\n',
)])
