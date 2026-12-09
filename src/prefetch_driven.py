"""Revalidate a frozen FastSD lookahead against live work at admission."""

from dataclasses import replace


def revalidate_batch(plan, pending):
    def valid(sl):
        item = pending.get(sl.work_id)
        if (item is None or item.proc_id != sl.proc_id or item.task_type != sl.task_type
                or item.state != "ready" or item.finished or not item.timing_ready
                or getattr(item, "cancel_pending", False)
                or item.cursor != sl.offset or item.remaining_tokens < sl.draft_token_count):
            return False
        bridge = item.bridge_pending if sl.task_type == "verify" else 0
        return sl.forward_token_count == sl.draft_token_count + bridge

    selected = [sl for sl in plan.ordered_slices if valid(sl)]
    work_ids = [sl.work_id for sl in selected]
    return replace(
        plan,
        selected_work_ids=work_ids,
        verify_slices=[sl for sl in selected if sl.task_type == "verify"],
        prefill_slices=[sl for sl in selected if sl.task_type == "prefill"],
        _selected_items=[pending[work_id] for work_id in work_ids],
        _all_items=[pending[item.work_id] for item in plan._all_items if item.work_id in pending],
        _prediction_queues=None,
        used_tokens=sum(sl.forward_token_count for sl in selected),
        slots_consumed=len(selected),
    )
