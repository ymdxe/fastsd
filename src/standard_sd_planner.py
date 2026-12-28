"""Budgeted batch admission for the standard speculative decoding baseline."""

from collections.abc import Iterable

# Shared execution records consumed by the target executor.
from .fastsd_scheduler import AdmissionPlan, ExecutionSlice, WorkItem


def plan_standard_sd(
    pending: Iterable[WorkItem], *, batch_size: int, token_budget: int, cycle: int = 0, admit_kv=None, stats=None,
    strict_fifo=True, validate_kv_budget=0,
) -> AdmissionPlan:
    """Pack arrival-ordered work subject to sequence and forward-token limits.

    Prefill can consume a partial prompt. Verify keeps a whole proposal when
    it fits in an empty batch. Only proposals larger than the configured
    budget need multiple forwards. A proposal that does not fit is left in
    place for the next batch. Only FastSD ablations may backfill gaps.
    """
    selected = []
    verify = []
    prefill = []
    sessions = set()
    budget_left = token_budget
    used_kv = 0

    def candidates():
        for item in pending:
            if item.finished or getattr(item, "cancel_pending", False) or not item.remaining_tokens:
                continue
            if item.state != "ready" or not item.timing_ready:
                if strict_fifo:
                    break
                continue
            yield item

    ready = candidates()
    if stats is not None:
        ready = list(ready)
        stats.update(pending_ready_count=len(ready), token_budget_skips=[], kv_rejections=0)
    for item in ready:
        if len(selected) == batch_size or budget_left <= 0:
            break
        remaining = item.remaining_tokens
        if item.proc_id in sessions:
            if strict_fifo:
                break
            continue

        is_verify = item.task_type == "verify"
        bridge = item.bridge_pending if is_verify else 0
        validate = item.request.get("validate_chain", False)
        needed = item.scheduling_tokens if validate else remaining + bridge
        if is_verify and min(needed, token_budget) > budget_left:
            if stats is not None:
                stats["token_budget_skips"].append(dict(work_id=item.work_id, proposal_tokens=remaining,
                                                        bridge_tokens=bridge, budget_left=budget_left,
                                                        selected_count=len(selected)))
            if strict_fifo:
                break
            continue
        # Validate keeps the entire proposal. Oversized prompts run alone
        # and the executor chunks their cache-only prefix.
        count = remaining if validate else min(remaining, budget_left - bridge)
        if count <= 0:
            if strict_fifo:
                break
            continue
        forward_tokens = needed if validate else count + bridge
        sl = ExecutionSlice(
            work_id=item.work_id, proc_id=item.proc_id, task_type=item.task_type,
            category=item.category, offset=item.cursor, draft_token_count=count,
            forward_token_count=forward_tokens, includes_bridge=bool(bridge),
        )
        peak = item.request["validate_kv_bytes"] if validate_kv_budget else 0
        if used_kv + peak > validate_kv_budget or (admit_kv is not None and not admit_kv(item, sl)):
            if stats is not None:
                stats["kv_rejections"] += 1
            if strict_fifo:
                break
            continue
        used_kv += peak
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
