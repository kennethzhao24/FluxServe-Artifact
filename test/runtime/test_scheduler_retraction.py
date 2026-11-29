"""Retraction, load-back and recovery in the native scheduler, driven directly through its bindings.

A small model of the engine runs each plan: write-backs are copied (their device pages' contents go to the host
pages), reported done, then load-backs are copied; a prefill row writes its prompt tokens into its pages; a decode row
writes one block of ``P`` positions from its frontier (LLaDA's layout: the first block starts at the block-aligned
prefill and holds the prompt's unaligned tail), commits the block's new tokens and reserves the next block. Every row's
positions before its frontier must hold the request's own tokens when the row is scheduled, so a page that was
attached but never filled shows up as a wrong token."""

from flux_scheduler import Cache, ExecutionEvent, ForwardEvent, RequestSpec, Scheduler, SchedulerConfig

P = 4                       # tokens per page and per block


def _flat(rows):
    return [int(x) for row in rows for x in row]


class Engine:
    def __init__(self, *, device_pages, host_pages=64, prefix_cache=True, batch=4, resident=4,
                 decode_with_prefill=True, retract_by_priority=False, keep_device=False):
        cfg = SchedulerConfig()
        cfg.page_size = P
        cfg.decode_input_tokens = P
        cfg.max_batch_size = batch
        cfg.max_resident_requests = resident
        cfg.max_scheduled_tokens = 4096
        cfg.num_device_pages = device_pages
        cfg.disable_l2_cache = host_pages <= 0
        if host_pages > 0:
            cfg.num_host_pages = host_pages
        cfg.disable_prefix_cache = not prefix_cache
        cfg.decode_with_prefill = decode_with_prefill
        cfg.retract_by_priority = retract_by_priority
        cfg.keep_device_after_write_back = keep_device
        self.s = Scheduler(cfg)
        self.device: dict[int, list] = {}      # device page -> the token at each of its slots
        self.host: dict[int, list] = {}
        self.tokens: dict[str, list] = {}      # the request's whole sequence: prompt, then its output
        self.frontier: dict[str, int] = {}     # the first position of the block it decodes next
        self.size: dict[str, int] = {}         # tokens the native scheduler holds for it (prompt, then committed)
        self.finished: set[str] = set()
        self.plans = []                        # per plan: (rows, write-back op ids, load-back op ids)
        self.retractions = 0
        self.dropped = []                      # requests the scheduler dropped (run with requeue)

    def submit(self, rid, prompt, output, prefill_length=None, arrival_seq=None):
        spec = RequestSpec()
        spec.request_id = rid
        spec.tokens = list(prompt)
        spec.prefill_length = len(prompt) if prefill_length is None else prefill_length
        if arrival_seq is not None:
            spec.arrival_seq = arrival_seq
        self.s.submit_requests([spec])
        self.tokens[rid] = list(prompt) + list(output)
        self.frontier[rid] = spec.prefill_length
        self.size[rid] = len(prompt)

    def _write(self, pages, pos, token):
        self.device.setdefault(pages[pos // P], [None] * P)[pos % P] = token

    def _check(self, rid, pages, frontier):
        for pos in range(frontier):
            held = self.device.get(pages[pos // P], [None] * P)[pos % P]
            assert held == self.tokens[rid][pos], (rid, pos, held, self.tokens[rid][pos])

    def step(self):
        plan = self.s.next_execution_plan()
        wb_ids, lb_ids = [], []
        for op in plan.cache:
            if type(op).__name__ == "WriteBackOp":
                for src, dst in zip(_flat(op.src_pages), _flat(op.dst_pages)):
                    self.host[dst] = list(self.device.get(src, [None] * P))
                wb_ids += [int(i) for i in op.op_ids]
                self.retractions += sum(bool(r) for r in op.is_retract)
        if wb_ids:
            event = ExecutionEvent()
            for op_id in wb_ids:
                done = Cache.WriteBackDoneEvent()
                done.op_id, done.success = op_id, True
                event.add_event(done)
            self.s.advance(event)
        for op in plan.cache:
            if type(op).__name__ == "LoadBackOp":
                for src, dst in zip(_flat(op.src_pages), _flat(op.dst_pages)):
                    self.device[dst] = list(self.host.get(src, [None] * P))
                lb_ids += [int(i) for i in op.op_ids]
        rows = []
        event, any_event = ExecutionEvent(), False
        for op in plan.forward:
            request_ids = list(op.request_ids)
            num_prefill = int(op.num_extends())
            cursor = 0
            for row, rid in enumerate(request_ids):
                pages = [int(p) for p in op.occupied_pages[row]]
                if row < num_prefill:
                    start, n = int(op.extend_prefix_lens[row]), int(op.input_lengths[row])
                    self._check(rid, pages, start)
                    chunk = list(op.input_ids)[cursor : cursor + n]
                    cursor += n
                    assert chunk == self.tokens[rid][start : start + n], rid
                    for pos in range(start, start + n):
                        self._write(pages, pos, self.tokens[rid][pos])
                    rows.append((rid, "P", len(pages)))
                    continue
                start = self.frontier[rid]
                self._check(rid, pages, start)
                for pos in range(start, start + P):
                    self._write(pages, pos, self.tokens[rid][pos] if pos < len(self.tokens[rid]) else -1)
                new = self.tokens[rid][self.size[rid] : start + P]
                self.frontier[rid] += P
                self.size[rid] += len(new)
                rows.append((rid, "D", len(pages)))
                ext = ForwardEvent.ExtendResult()
                ext.request_id, ext.tokens = rid, new
                event.add_event(ext)
                if self.size[rid] >= len(self.tokens[rid]):
                    fin = ForwardEvent.Finish()
                    fin.request_id = rid
                    event.add_event(fin)
                    self.finished.add(rid)
                else:
                    upd = ForwardEvent.UpdateReserveNumTokens()
                    upd.request_id, upd.reserve_num_tokens_in_next_schedule_event = rid, P
                    event.add_event(upd)
                any_event = True
        if any_event:
            self.s.advance(event)
        self.plans.append((rows, wb_ids, lb_ids))
        return rows

    def run(self, rids, limit=500, requeue=False):
        """Plans until ``rids`` finish. A request the scheduler drops fails the run, or with ``requeue`` comes back
        as the adapter's recompute preemption sends it: its prompt and committed tokens as one prefill."""
        for _ in range(limit):
            if all(rid in self.finished for rid in rids):
                return
            self.step()
            dropped = [rid for rid in rids if rid not in self.finished and self.s.get_request_token_size(rid) < 0]
            assert requeue or not dropped, f"dropped {dropped}"
            for rid in dropped:
                self.dropped.append(rid)
                held = self.tokens[rid][: self.size[rid]]
                self.submit(rid, held, self.tokens[rid][self.size[rid]:])
        raise AssertionError(f"not finished after {limit} plans: {[r for r in rids if r not in self.finished]}")

    def priorities(self, values):
        event = ExecutionEvent()
        for rid, p in values.items():
            upd = ForwardEvent.UpdatePriority()
            upd.request_id, upd.priority = rid, float(p)
            event.add_event(upd)
        self.s.advance(event)


def _tokens(seed, n):
    return [20 + (seed * 131 + 7 * i) % 900 for i in range(n)]


def _tokens(seed, n):
    return [20 + (seed * 131 + 7 * i) % 900 for i in range(n)]


def _finish_and_drain(eng, rid, prompt, output, prefill_length):
    """``rid`` runs to its end; the plans after it copy its write-back (its pages go to the host tier)."""
    eng.submit(rid, prompt, output, prefill_length=prefill_length)
    eng.run([rid])
    for _ in range(2):
        eng.step()


def test_a_plan_that_retracts_still_loads_back_what_its_first_chunk_attached():
    # x finishes; its two full pages go to the host and its device copy is dropped. z decodes until three pages are
    # free. y repeats x's prompt: its first chunk attaches two device pages to x's host-only pages and takes the third
    # for its first block, which leaves no page for any decode row, so the plan retracts z. y's load-back must still
    # be in that plan: without it y decodes over pages that were never filled.
    eng = Engine(device_pages=12, host_pages=64)
    prompt = _tokens(1, 9)
    _finish_and_drain(eng, "x", prompt, _tokens(2, 4), 8)
    eng.submit("z", _tokens(3, 9), _tokens(4, 24), prefill_length=8)       # 9 pages at its end, of 11
    while eng.s.available_kv_pages() != 3:
        eng.step()
    eng.submit("y", prompt, _tokens(5, 8), prefill_length=8)
    rows, write_backs, load_backs = (eng.step(), *eng.plans[-1][1:])
    assert rows == [] and write_backs and load_backs          # the retraction's write-back and y's load-back
    eng.run(["y", "z"])
    assert eng.retractions >= 1


def test_without_the_host_tier_the_worst_request_is_dropped_even_without_a_full_page():
    # No host tier, retraction by priority. a (priority 1) has grown for several blocks; b (priority 2, the worse)
    # arrives and its prefill takes the last free pages, so that no row fits. b has no full page yet: a retraction
    # would have nothing to write back and would leave it holding its pages, after which a, the better request, would
    # be the one dropped. b is dropped instead (and comes back with recompute), a runs on, and nothing is retracted.
    eng = Engine(device_pages=8, host_pages=0, prefix_cache=False, retract_by_priority=True)
    eng.submit("a", _tokens(1, 3), _tokens(2, 20))
    for _ in range(30):
        if eng.s.available_kv_pages() <= 2:
            break
        eng.step()
    eng.submit("b", _tokens(3, 3), _tokens(4, 8))
    eng.priorities({"a": 1.0, "b": 2.0})
    for _ in range(40):
        if {"a", "b"} <= eng.finished:
            break
        eng.step()
        assert eng.s.retracted_size() == 0                     # nothing stays retracted without a host tier
        if "b" not in eng.finished and eng.s.get_request_token_size("b") < 0:
            eng.dropped.append("b")
            eng.submit("b", eng.tokens["b"][: eng.size["b"]], eng.tokens["b"][eng.size["b"]:])
            eng.priorities({"b": 2.0})
        assert eng.s.get_request_token_size("a") >= 0 or "a" in eng.finished
    assert {"a", "b"} <= eng.finished and eng.dropped == ["b"]


def test_with_more_residents_than_rows_a_retracted_request_competes_for_rows_by_priority():
    # Four residents share two rows, ranked r, s, d1, d2. r, the longest, is retracted when the pool runs out; it is
    # loaded back as soon as its pages fit, ahead of d1 and d2 in decode, instead of waiting until fewer requests than
    # rows can decode (here: until a request has finished).
    eng = Engine(device_pages=18, host_pages=64, prefix_cache=False, batch=2, resident=4)
    eng.submit("r", _tokens(1, 9), _tokens(2, 24), prefill_length=8)
    for _ in range(3):
        eng.step()
    eng.submit("s", _tokens(7, 9), _tokens(8, 4), prefill_length=8)
    eng.submit("d1", _tokens(3, 9), _tokens(4, 24), prefill_length=8)
    eng.submit("d2", _tokens(5, 9), _tokens(6, 24), prefill_length=8)
    eng.priorities({"r": 0.0, "s": 0.5, "d1": 1.0, "d2": 2.0})
    retracted = back = None
    finished_before_back = set()
    for k in range(100):
        if {"r", "s", "d1", "d2"} <= eng.finished:
            break
        rows = eng.step()
        if retracted is None and eng.retractions:
            retracted = k
        if retracted is not None and back is None and k > retracted and any(rid == "r" for rid, _, _ in rows):
            back, finished_before_back = k, set(eng.finished)
    assert {"r", "s", "d1", "d2"} <= eng.finished
    assert retracted is not None and back is not None
    assert not finished_before_back & {"d1", "d2"}


def test_a_request_loaded_back_from_the_host_does_not_keep_its_host_copy_locked():
    # A host tier of 10 pages for three requests on a small pool: a is retracted and comes back, then c has to be
    # retracted too. a's host copy is redundant once a runs again from the device; while a kept it locked, the host
    # tier could not evict it, c's retraction found no host pages and c was dropped.
    eng = Engine(device_pages=20, host_pages=10, prefix_cache=False, batch=3, resident=3)
    eng.submit("a", _tokens(1, 9), _tokens(2, 32), prefill_length=8)
    eng.submit("b", _tokens(3, 9), _tokens(4, 16), prefill_length=8)
    eng.submit("c", _tokens(5, 9), _tokens(6, 40), prefill_length=8)
    eng.run(["a", "b", "c"])
    assert eng.retractions >= 2


def _event(*items):
    event = ExecutionEvent()
    for item in items:
        event.add_event(item)
    return event


def _abort(rid):
    ev = ForwardEvent.Abort()
    ev.request_id = rid
    return ev


def _until_retracting(eng):
    """Plans until one emits a retraction's write-back; returns its op ids, not reported done."""
    for _ in range(40):
        plan = eng.s.next_execution_plan()
        ops = [op for op in plan.cache if type(op).__name__ == "WriteBackOp" and any(op.is_retract)]
        rows, event = [], ExecutionEvent()
        for op in plan.forward:
            for rid in op.request_ids:
                ext = ForwardEvent.ExtendResult()
                ext.request_id, ext.tokens = rid, [7] * P
                event.add_event(ext)
                upd = ForwardEvent.UpdateReserveNumTokens()
                upd.request_id, upd.reserve_num_tokens_in_next_schedule_event = rid, P
                event.add_event(upd)
                rows.append(rid)
        if rows:
            eng.s.advance(event)
        if ops:
            return [int(i) for op in ops for i in op.op_ids]
    raise AssertionError("no retraction")


def test_an_abort_while_a_retractions_copy_runs_then_its_write_back_done_is_harmless():
    eng = Engine(device_pages=8, host_pages=64, prefix_cache=False)
    eng.submit("a", _tokens(1, 9), _tokens(2, 40), prefill_length=8)
    eng.submit("b", _tokens(3, 9), _tokens(4, 40), prefill_length=8)
    op_ids = _until_retracting(eng)
    for rid in ("a", "b"):
        eng.s.advance(_event(_abort(rid)))
    done = Cache.WriteBackDoneEvent()
    done.op_id, done.success = op_ids[0], True
    eng.s.advance(_event(done))                      # used to raise: WriteBackDoneEvent on Finished
    eng.s.next_execution_plan()
    assert eng.s.get_request_token_size("a") < 0 and eng.s.get_request_token_size("b") < 0


def test_reserves_and_tokens_for_requests_without_a_decode_row_do_not_end_the_engine():
    eng = Engine(device_pages=64, host_pages=0, prefix_cache=False)
    eng.submit("p", _tokens(1, 9), _tokens(2, 8), prefill_length=8)
    eng.s.next_execution_plan()                      # its prefill row: PrefillDone
    upd = ForwardEvent.UpdateReserveNumTokens()
    upd.request_id, upd.reserve_num_tokens_in_next_schedule_event = "p", 2 * P
    eng.submit("w", _tokens(3, 9), _tokens(4, 8), prefill_length=8)
    ext = ForwardEvent.ExtendResult()
    ext.request_id, ext.tokens = "w", [5, 6]
    eng.s.advance(_event(upd, ext))                  # PrefillDone and Submitted keep their state
    assert eng.s.get_request_token_size("w") == 9    # the stray tokens were not appended


def test_a_nan_priority_is_refused():
    import pytest

    eng = Engine(device_pages=64, host_pages=0)
    eng.submit("a", _tokens(1, 9), _tokens(2, 8), prefill_length=8)
    with pytest.raises(ValueError):
        eng.priorities({"a": float("nan")})


def test_a_live_request_id_cannot_be_submitted_again_but_an_ended_one_can():
    import pytest

    eng = Engine(device_pages=64, host_pages=0)
    eng.submit("a", _tokens(1, 9), _tokens(2, 8), prefill_length=8)
    with pytest.raises(ValueError):
        eng.submit("a", _tokens(1, 9), _tokens(2, 8), prefill_length=8)
    eng.s.advance(_event(_abort("a")))               # aborted: it leaves at the next plan
    eng.submit("a", _tokens(5, 9), _tokens(6, 8), prefill_length=8)
    eng.run(["a"])
