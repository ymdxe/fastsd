"""Single-owner FastSD prediction state. A pool slot counts one logical RPC."""

from dataclasses import dataclass

from .fastsd_scheduler import (
    FASTSD_VERIFY_WRR_ORDER, RankedVisits, WorkItem, compute_priority_score, plan_iteration,
)


@dataclass
class Generation:
    phase: str
    number: int = 1
    admitted: int = 0
    started: bool = False


@dataclass(frozen=True)
class Member:
    item: WorkItem
    generation: Generation
    slot: int
    score: float


def phase(item):
    # A first Validate carries a prompt and a proposal in one atomic RPC.
    # It uses Prefill scoring and a P slot, with Verify execution.
    return "prefill" if item.is_logical_prefill else "verify"


def runnable(item):
    return (item.state == "ready" and not item.finished and item.remaining_tokens > 0
            and item.timing_ready and not getattr(item, "cancel_pending", False))


class PredictedPools:
    def __init__(self, batch_size, *, fifo=False):
        if batch_size < 1:
            raise ValueError("pool capacity must be positive")
        self.fifo = fifo
        self.capacity = batch_size
        self.tail = {kind: Generation(kind) for kind in ("prefill", "verify")}
        self.members = {}

    def started(self, plan):
        """Open lookahead when the first forward of a generation starts."""
        for sl in plan.ordered_slices:
            member = self.members[sl.work_id]
            member.generation.started = True
            if sl.draft_token_count == member.item.remaining_tokens:
                # The executor now owns this final slice. Its session stays
                # reserved until commit, but is no longer a pool member.
                del self.members[sl.work_id]

    def refresh(self, pending, *, cursor, now, accept_stats, category_for,
                latency_priority=True, reserved_pids=()):
        """Extend each tail, counting consumed/cancelled slots for its lifetime.

        At most two generations per phase. Even a successor that has
        backfilled a cold head cannot open a third generation.
        """
        occupied = set(reserved_pids)
        live = {kind: set() for kind in self.tail}
        for key, member in list(self.members.items()):
            item = member.item
            if (pending.get(key) is not item or item.finished or item.remaining_tokens <= 0
                    or getattr(item, "cancel_pending", False)
                    or item.state not in ("ready", "reserved", "running")):
                del self.members[key]
                continue
            if item.state == "ready":
                # Only the numeric priority is frozen. Length thresholds
                # and overdue Prefill service continue to follow FastSD.
                item.category = category_for(item)
            occupied.add(item.proc_id)
            live[member.generation.phase].add(member.generation.number)
        added = []
        for kind, tail in self.tail.items():
            if tail.admitted == self.capacity:
                if live[kind] and (not tail.started or live[kind] != {tail.number}):
                    continue
                # An entirely cancelled generation has no possible first forward.
                tail = self.tail[kind] = Generation(kind, tail.number + 1)
            eligible = []
            for item in pending.values():
                if item.proc_id in occupied or not runnable(item) or phase(item) != kind:
                    continue
                item.category = category_for(item)
                eligible.append(item)
            if not eligible:
                continue
            scores = {item.work_id: 0.0 if self.fifo else compute_priority_score(
                item.request, accept_stats, now=now, latency_priority=latency_priority)
                for item in eligible}
            visits = RankedVisits(eligible, scores, fifo=self.fifo)
            step = cursor
            while True:
                item = visits.take(FASTSD_VERIFY_WRR_ORDER[step % len(FASTSD_VERIFY_WRR_ORDER)])
                if item is None:
                    break
                if item.proc_id in occupied:
                    continue
                if tail.admitted == self.capacity:
                    if not tail.started or any(n < tail.number for n in live[kind]):
                        break
                    tail = self.tail[kind] = Generation(kind, tail.number + 1)
                tail.admitted += 1
                member = Member(item, tail, tail.admitted, scores[item.work_id])
                self.members[item.work_id] = member
                occupied.add(item.proc_id)
                added.append(member)
                step += 1
        return added

    def available(self):
        return [m.item for m in self.members.values() if runnable(m.item)]

    def current_ids(self):
        """All remaining predecessors, including those still waiting for KV."""
        heads = {kind: gen.number for kind, gen in self.tail.items()}
        for member in self.members.values():
            gen = member.generation
            heads[gen.phase] = min(heads[gen.phase], gen.number)
        current = {kind: set() for kind in heads}
        for key, member in self.members.items():
            gen = member.generation
            if gen.number == heads[gen.phase]:
                current[gen.phase].add(key)
        return current

    def plan(self, pending, ready, *, cursor, cycle, token_budget, demand=False,
             validate_kv_budget=0, admit_kv=None):
        queues = {"verify": {}, "prefill": {}}
        current = self.current_ids()
        deferred = {kind: set() for kind in current}
        # A cold row keeps its place and first access to the next H1
        # forecast, but cannot block runnable successors. FIFO stays strict.
        if not self.fifo and not demand:
            ready_ids = {item.work_id for item in ready}
            for keys in current.values():
                keys.intersection_update(ready_ids)
        for item in ready:
            kind = self.members[item.work_id].generation.phase
            if item.work_id not in current[kind]:
                deferred[kind].add(item.work_id)
            queues[item.task_type].setdefault(item.category, []).append(item)
        plan = plan_iteration(
            queues, token_budget, current_cycle=cycle, wrr_cursor=cursor,
            max_num_seqs=1 if demand else self.capacity, backfill=not self.fifo,
            admit_kv=admit_kv, validate_kv_budget=validate_kv_budget,
            selection_policy="fifo" if self.fifo else "legacy",
            frozen_scores={item.work_id: self.members[item.work_id].score for item in ready},
            generation_gates=[(current[kind], keys) for kind, keys in deferred.items() if keys and current[kind]],
        )
        # Age waiting Prefills even when outside the pool or blocked on KV.
        plan._all_items = list(pending.values())
        plan._device_ready_plan = not demand
        return plan
