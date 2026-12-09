"""Map node4 draft workers to its CPU and physical NPU cards."""

import argparse
import json
import os
import re


def parse_node4_draft_layout(spec, total_workers):
    counts = {}
    cards = []
    physical_devices = []
    logical_devices = []
    for entry in spec.split(","):
        match = re.fullmatch(r"(cpu|[0-7])=([1-9][0-9]{0,8})", entry.strip())
        if match is None:
            raise ValueError("expected cpu=COUNT or NPU_INDEX=COUNT with a positive count")
        device, count = match[1], int(match[2])
        if device in counts:
            raise ValueError(f"duplicate node4 draft device {device}")
        counts[device] = count
    if not 0 < total_workers == sum(counts.values()):
        raise ValueError(f"node4 draft layout sums to {sum(counts.values())}, expected {total_workers}")
    if len(counts.keys() - {"cpu"}) > 7:
        raise ValueError("node4 draft layout supports at most seven NPU cards")
    for device, count in counts.items():
        if device == "cpu":
            physical_devices.extend(["cpu"] * count)
            logical_devices.extend(["cpu"] * count)
        else:
            physical_devices.extend([f"npu:{device}"] * count)
            logical_devices.extend([f"npu:{len(cards)}"] * count)
            cards.append(device)
    return counts, cards, physical_devices, logical_devices


def configured_worker_devices(count, *, visible_cards=None):
    raw = os.environ.get("FASTSD_WORKER_DEVICES")
    if not raw:
        return None
    devices = json.loads(raw)
    if visible_cards is None:
        visible_cards = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    allowed = {"cpu"} | {f"npu:{index}" for index, card in enumerate(visible_cards) if card}
    if not isinstance(devices, list) or len(devices) != count or any(
        not isinstance(device, str) or device not in allowed for device in devices
    ):
        raise ValueError(f"FASTSD_WORKER_DEVICES must assign {count} workers to CPU or a visible NPU")
    return devices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout")
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    try:
        counts, cards, _, devices = parse_node4_draft_layout(args.layout, args.workers)
    except ValueError as error:
        parser.error(str(error))
    print(",".join(cards))
    print(json.dumps(devices, separators=(",", ":")))
    print(counts.get("cpu", 0))
    print(" ".join(str(counts[card]) for card in cards))
