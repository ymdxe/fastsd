"""Arrival-process helpers used by the edge benchmark client."""

from decimal import Context, Decimal
import heapq
import math
import random
from typing import Any, List, Sequence, Tuple

ARRIVAL_DISTRIBUTIONS = ("immediate", "poisson", "staggered_rr", "staggered_poisson")
PACED_ARRIVAL_DISTRIBUTIONS = ("staggered_rr", "staggered_poisson")
_LN_CTX = Context(prec=40)


def _decimal_positive(value: float, name: str) -> Decimal:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return Decimal(str(fval))


def _expovariate_decimal(rng: random.Random, rate_rps: float) -> float:
    """Match the workbench's platform-independent Decimal exponential draw."""
    return -float(_LN_CTX.ln(Decimal.from_float(1.0 - rng.random()))) / float(rate_rps)


def effective_min_gap_s(
    global_rps: float,
    *,
    mode: str,
    min_gap_s: float = 0.0,
    min_gap_ratio: float | None = None,
    jitter_ratio: float = 0.0,
) -> float:
    """Compute the minimum allowed gap (seconds) between consecutive global arrivals."""
    if mode not in PACED_ARRIVAL_DISTRIBUTIONS:
        raise ValueError(f"unsupported paced arrival mode: {mode!r}")
    rps = float(global_rps)
    if not math.isfinite(rps) or rps <= 0.0:
        raise ValueError("global_rps must be finite and positive")
    gap_s = float(min_gap_s)
    if not math.isfinite(gap_s) or gap_s < 0.0:
        raise ValueError("min_gap_s must be finite and non-negative")
    jitter = float(jitter_ratio)
    if not math.isfinite(jitter) or not (0.0 <= jitter <= 0.25):
        raise ValueError("jitter_ratio must be in [0, 0.25]")
    if min_gap_ratio is None:
        ratio = max(0.0, 1.0 - 2.0 * jitter) if mode == "staggered_rr" else 0.5
    else:
        ratio = float(min_gap_ratio)
        if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
            raise ValueError("min_gap_ratio must be in [0, 1]")
    return max(gap_s, ratio / rps)


def _deficit_select(weights: Sequence[Decimal], counts: list[int], last_used: list[int], step: int, total: Decimal) -> int:
    best_idx = 0
    best_key = None
    step_dec = Decimal(step)
    for idx, weight in enumerate(weights):
        deficit = step_dec * weight - Decimal(counts[idx]) * total
        key = (deficit, -last_used[idx], weight, -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_idx = idx
    counts[best_idx] += 1
    last_used[best_idx] = step
    return best_idx


def interleaved_slot_order(
    slot_rates: Sequence[float],
    count: int,
    *,
    slot_groups: Sequence[Any] | None = None,
) -> List[int]:
    """Return a deterministic, group-interleaved weighted slot sequence.

    Uses exact ``Decimal`` deficit tracking with least-recently-used tie
    breaking so proportional slot weights are met without clustering
    consecutive arrivals on the same host/group (e.g. a 2/2/4 CPU split
    alternates away from the 4-slot node on every adjacent arrival).
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    if slot_groups is not None and len(slot_groups) != len(slot_rates):
        raise ValueError("slot_groups must match slot_rates length")
    if count == 0:
        return []

    group_keys: list[Any] = []
    group_index: dict[Any, int] = {}
    group_slots: list[list[int]] = []
    group_slot_weights: list[list[Decimal]] = []
    for idx, raw_rate in enumerate(slot_rates):
        rate = float(raw_rate)
        if not math.isfinite(rate) or rate < 0.0:
            raise ValueError("slot_rates must be finite and non-negative")
        if rate == 0.0:
            continue
        weight = Decimal(str(rate))
        gkey = idx if slot_groups is None else slot_groups[idx]
        gidx = group_index.get(gkey)
        if gidx is None:
            gidx = len(group_keys)
            group_index[gkey] = gidx
            group_keys.append(gkey)
            group_slots.append([])
            group_slot_weights.append([])
        group_slots[gidx].append(idx)
        group_slot_weights[gidx].append(weight)

    if not group_keys:
        raise ValueError("at least one slot rate must be positive")

    group_weights = [sum(ws, Decimal(0)) for ws in group_slot_weights]
    total_weight = sum(group_weights, Decimal(0))
    group_counts = [0] * len(group_keys)
    group_last = [-1] * len(group_keys)
    member_counts = [[0] * len(slots) for slots in group_slots]
    member_last = [[-1] * len(slots) for slots in group_slots]
    member_steps = [0] * len(group_keys)

    order: List[int] = []
    for step in range(count):
        gidx = _deficit_select(group_weights, group_counts, group_last, step, total_weight)
        mstep = member_steps[gidx]
        midx = _deficit_select(
            group_slot_weights[gidx],
            member_counts[gidx],
            member_last[gidx],
            mstep,
            group_weights[gidx],
        )
        member_steps[gidx] = mstep + 1
        order.append(group_slots[gidx][midx])
    return order


def paced_arrival_schedule(
    slot_rates: Sequence[float],
    duration_s: float,
    *,
    mode: str,
    seed: int,
    slot_groups: Sequence[Any] | None = None,
    min_gap_s: float = 0.0,
    min_gap_ratio: float | None = None,
    jitter_ratio: float = 0.0,
    start_at_zero: bool = True,
    seed_stride_base: int = 0,
) -> List[Tuple[float, int, int]]:
    """Generate globally paced ``(offset_s, slot_idx, seq)`` arrivals in ``[0, duration_s)``.

    - ``staggered_rr``: emits evenly spaced global arrivals (with optional
      bounded uniform jitter) routed along :func:`interleaved_slot_order`.
    - ``staggered_poisson``: preserves each draft's independent Poisson stream
      while staggering initial phases across slots and enforcing a global
      minimum inter-arrival gap so bursts cannot slam multiple drafts at once.
    """
    dur = float(duration_s)
    if not math.isfinite(dur) or dur <= 0.0:
        raise ValueError("duration_s must be finite and positive")
    if slot_groups is not None and len(slot_groups) != len(slot_rates):
        raise ValueError("slot_groups must match slot_rates length")
    rates = [float(r) for r in slot_rates]
    if any((not math.isfinite(r) or r < 0.0) for r in rates):
        raise ValueError("slot_rates must be finite and non-negative")
    active = [idx for idx, r in enumerate(rates) if r > 0.0]
    if not active:
        raise ValueError("at least one slot rate must be positive")

    total_rate_dec = sum((Decimal(str(rates[i])) for i in active), Decimal(0))
    global_rps = float(total_rate_dec)
    eff_gap = effective_min_gap_s(
        global_rps,
        mode=mode,
        min_gap_s=min_gap_s,
        min_gap_ratio=min_gap_ratio,
        jitter_ratio=jitter_ratio,
    )
    dt = 1.0 / global_rps

    if mode == "staggered_rr":
        jitter = float(jitter_ratio)
        rng = random.Random(int(seed) + int(seed_stride_base))
        step_dec = max(Decimal(1) / total_rate_dec, Decimal(str(eff_gap))) if jitter == 0.0 else (Decimal(1) / total_rate_dec)
        timestamps: List[float] = []
        k = 0 if start_at_zero else 1
        prev_t: float | None = None
        while True:
            base = float(_LN_CTX.multiply(Decimal(k), step_dec))
            if jitter > 0.0:
                t = max(0.0, base + rng.uniform(-jitter * dt, jitter * dt))
            else:
                t = base
            if prev_t is not None and t < prev_t + eff_gap:
                t = prev_t + eff_gap
            if t >= dur:
                break
            timestamps.append(t)
            prev_t = t
            k += 1
        slots = interleaved_slot_order(rates, len(timestamps), slot_groups=slot_groups)
        seqs = [0] * len(rates)
        events: List[Tuple[float, int, int]] = []
        for t, slot in zip(timestamps, slots, strict=True):
            events.append((t, slot, seqs[slot]))
            seqs[slot] += 1
        return events

    # staggered_poisson: stagger every active slot's starting phase in group-interleaved order.
    unit_rates = [1.0 if r > 0.0 else 0.0 for r in rates]
    phase_order = interleaved_slot_order(unit_rates, len(active), slot_groups=slot_groups)
    raw_events: List[Tuple[float, int, int]] = []
    for rank, slot in enumerate(phase_order):
        r = rates[slot]
        rng = random.Random(int(seed) + int(seed_stride_base) + slot)
        t = float(rank) * dt
        seq = 0
        if start_at_zero:
            if t < dur:
                raw_events.append((t, slot, seq))
                seq += 1
            else:
                continue
        while (t := t + _expovariate_decimal(rng, r)) < dur:
            raw_events.append((t, slot, seq))
            seq += 1
    raw_events.sort()

    paced: List[Tuple[float, int, int]] = []
    prev_t = None
    for t, slot, seq in raw_events:
        if prev_t is not None and eff_gap > 0.0 and t < prev_t + eff_gap:
            t = prev_t + eff_gap
        if t >= dur:
            break
        paced.append((t, slot, seq))
        prev_t = t
    return paced


def paced_series_offsets(
    num_arrivals: int,
    rate_rps: float,
    *,
    mode: str,
    seed: int,
    num_drafts: int = 1,
    min_gap_s: float = 0.0,
    min_gap_ratio: float | None = None,
    jitter_ratio: float = 0.0,
    start_at_zero: bool = True,
) -> List[float]:
    """Return ``num_arrivals`` monotonically ordered, globally paced arrival offsets."""
    if num_arrivals < 0:
        raise ValueError("num_arrivals must be non-negative")
    if num_arrivals == 0:
        return []
    drafts = max(1, int(num_drafts))
    rate_dec = _decimal_positive(rate_rps, "rate_rps")
    rps = float(rate_dec)
    eff_gap = effective_min_gap_s(
        rps,
        mode=mode,
        min_gap_s=min_gap_s,
        min_gap_ratio=min_gap_ratio,
        jitter_ratio=jitter_ratio,
    )
    dt = 1.0 / rps

    if mode == "staggered_rr":
        jitter = float(jitter_ratio)
        rng = random.Random(int(seed))
        step_dec = max(Decimal(1) / rate_dec, Decimal(str(eff_gap))) if jitter == 0.0 else (Decimal(1) / rate_dec)
        offsets: List[float] = []
        base_idx = 0 if start_at_zero else 1
        prev_t: float | None = None
        for i in range(num_arrivals):
            base = float(_LN_CTX.multiply(Decimal(base_idx + i), step_dec))
            t = max(0.0, base + rng.uniform(-jitter * dt, jitter * dt)) if jitter > 0.0 else base
            if prev_t is not None and t < prev_t + eff_gap:
                t = prev_t + eff_gap
            offsets.append(t)
            prev_t = t
        return offsets

    # staggered_poisson across ``drafts`` streams of rate ``rps / drafts`` via exact min-heap.
    per_draft_rate = rps / drafts
    rngs = [random.Random(int(seed) + d) for d in range(drafts)]
    heap: List[Tuple[float, int, int]] = []
    for d in range(drafts):
        t0 = float(d) * dt
        if not start_at_zero:
            t0 += _expovariate_decimal(rngs[d], per_draft_rate)
        heapq.heappush(heap, (t0, d, 0))
    offsets = []
    prev_t = None
    while len(offsets) < num_arrivals:
        raw_t, d, seq = heapq.heappop(heap)
        t = raw_t
        if prev_t is not None and eff_gap > 0.0 and t < prev_t + eff_gap:
            t = prev_t + eff_gap
        offsets.append(t)
        prev_t = t
        next_t = raw_t + _expovariate_decimal(rngs[d], per_draft_rate)
        heapq.heappush(heap, (next_t, d, seq + 1))
    return offsets


def poisson_arrival_offsets(
    num_arrivals: int,
    rate_rps: float,
    seed: int,
) -> List[float]:
    """Return cumulative arrival offsets for a Poisson process.

    A Poisson process has exponentially distributed inter-arrival times.  The
    first request is delayed by one sampled inter-arrival interval as well,
    which keeps the finite benchmark faithful to the configured process.
    """
    if num_arrivals < 0:
        raise ValueError("num_arrivals must be non-negative")
    if rate_rps <= 0:
        raise ValueError("rate_rps must be positive")

    rng = random.Random(seed)
    offsets: List[float] = []
    elapsed = 0.0
    for _ in range(num_arrivals):
        elapsed += rng.expovariate(rate_rps)
        offsets.append(elapsed)
    return offsets


def shard_samples(
    samples: Sequence[Any],
    num_shards: int,
    shard_id: int,
    max_items: int,
) -> List[Tuple[int, Any]]:
    """Round-robin samples while preserving each item's global index.

    ``max_items <= 0`` means no per-shard limit, which is useful for a full
    dataset run.
    """
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("shard_id must be in [0, num_shards)")

    selected = [
        (index, sample)
        for index, sample in enumerate(samples)
        if index % num_shards == shard_id
    ]
    if max_items > 0:
        return selected[:max_items]
    return selected


def replica_request_id(dataset, node, worker, source_index):
    return f"{dataset}-{node}-d{worker:03d}-s{source_index:06d}"


def source_sample_id(sample, index):
    return sample.get("sample_id", sample.get("task_id", sample.get("question_id", index)))
