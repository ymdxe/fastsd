"""Budgeted batch admission for the standard speculative decoding baseline."""

from collections.abc import Iterable

# Shared execution records consumed by the target executor.
from .fastsd_scheduler import AdmissionPlan, ExecutionSlice, WorkItem


def plan_standard_sd(
    pending: Iterable[WorkItem], *, batch_size: int, token_budget: int, cycle: int = 0, admit_kv=None, stats=None,
) -> AdmissionPlan:
    """Pack arrival-ordered work subject to sequence and forward-token limits.

    Prefill can consume a partial prompt. Verify keeps a whole proposal when
    it fits in an empty batch. Only proposals larger than the configured
    budget need multiple forwards. A proposal that does not fit is left in
    arrival order for the next batch, and later requests may fill the gap.
    """
    selected = []
    verify = []
    prefill = []
    sessions = set()
    budget_left = token_budget
    ready = (item for item in pending if not item.finished and not getattr(item, "cancel_pending", False) and item.state == "ready"
             and item.timing_ready and item.remaining_tokens > 0)
    if stats is not None:
        ready = list(ready)
        stats.update(pending_ready_count=len(ready), token_budget_skips=[], kv_rejections=0)
    for item in ready:
        if len(selected) == batch_size or budget_left == 0:
            break
        remaining = item.remaining_tokens
        if item.proc_id in sessions:
            continue

        is_verify = item.task_type == "verify"
        bridge = item.bridge_pending if is_verify else 0
        if is_verify and min(remaining + bridge, token_budget) > budget_left:
            if stats is not None:
                stats["token_budget_skips"].append(dict(work_id=item.work_id, proposal_tokens=remaining,
                                                        bridge_tokens=bridge, budget_left=budget_left,
                                                        selected_count=len(selected)))
            continue
        count = min(remaining, budget_left - bridge)
        if count <= 0:
            continue
        forward_tokens = count + bridge
        sl = ExecutionSlice(
            work_id=item.work_id, proc_id=item.proc_id, task_type=item.task_type,
            category=item.category, offset=item.cursor, draft_token_count=count,
            forward_token_count=forward_tokens, includes_bridge=bool(bridge),
        )
        if admit_kv is not None and not admit_kv(item, sl):
            if stats is not None:
                stats["kv_rejections"] += 1
            continue
        (verify if is_verify else prefill).append(sl)
        selected.append(item)
        sessions.add(item.proc_id)
        budget_left -= forward_tokens

    if stats is not None:
        skips = stats["token_budget_skips"]
        stats.update(budget_left=budget_left, selected_count=len(selected), selected_verify_count=len(verify),
                     selected_prefill_count=len(prefill), token_budget_skip_count=len(skips),
                     backfilled_count=len(selected) - skips[0]["selected_count"] if skips else 0)
    return AdmissionPlan(
        verify_slices=verify, prefill_slices=prefill, used_tokens=token_budget - budget_left,
        token_budget=token_budget, max_num_seqs=batch_size, next_wrr_cursor=0,
        next_cycle=cycle + bool(selected), slots_consumed=len(selected),
        selected_work_ids=[item.work_id for item in selected], _selected_items=selected,
        start_cycle=cycle,
    )
