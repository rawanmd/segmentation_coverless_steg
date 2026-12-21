"""Protocol replay over pinned feature records. No fitting or attack-informed selection here."""
from collections import Counter

import numpy as np

import fresh_eval as fe
from coverless_steg import compute_bit_errors, string_to_binary

ATTACKS = fe.CONDITIONS[1:]
CHUNKS = tuple(f"{i:05b}" for i in range(32))
MESSAGES = tuple(map(string_to_binary, fe.MESSAGES + fe.MESSAGES_40))


def probe(sender, receiver, maps, sources, messages):
    """Each request starts at width 5. A missing embedding loses every requested bit."""
    errors = {a: [] for a in ATTACKS}
    widths, carriers, distinct = Counter(), [], []
    delivered = 0
    for bits in messages:
        payload = sender.embed(bits, max_window_size=5, prefix_maps=maps)
        keys, width, pad = payload
        widths[width] += 1
        if payload == ([], -1, -1):
            for a in ATTACKS:
                errors[a].append(len(bits))
            continue
        if not (1 <= width <= 5 and 0 <= pad < width and width * len(keys) - pad == len(bits)):
            raise ValueError("Invalid payload")
        if receiver.extract(payload, source=sources["clean"]) != bits:
            raise ValueError("Clean round trip failed")
        delivered += len(bits)
        carriers.extend(keys)
        distinct.append(len(set(keys)))
        for a in ATTACKS:
            decoded = receiver.extract(payload, source=sources[a])
            if len(decoded) != len(bits):
                raise ValueError(f"Invalid receiver length for {a}")
            errors[a].append(compute_bit_errors(bits, decoded)[0])

    rates = np.array(list(errors.values())) / np.array(list(map(len, messages)))
    return {
        "requests": len(messages), "failures": widths[-1],
        "fallback": sum(widths[w] for w in range(1, 5)), "widths": dict(widths),
        "delivered_bits": delivered, "transmissions": len(carriers),
        "bits_per_carrier": delivered / len(carriers) if carriers else None,
        "distinct_carriers": len(set(carriers)),
        "distinct_range": [min(distinct), max(distinct)] if distinct else None,
        "per_attack_errors": {a: sum(e) for a, e in errors.items()},
        "per_attack_ber": dict(zip(ATTACKS, rates.mean(axis=1).tolist())),
        "ber": float(rates.mean()), "mean_within_attack_variance": float(rates.var(axis=1).mean()),
    }


def score_pool(spec, cache, keys):
    """One sorted carrier pool, two independent adapters, same five attacks and messages."""
    if spec.uses_sim:
        raise ValueError("Requires a clean-only sender")
    keys = sorted(keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected a nonempty pool without repeats")
    sources = {c: {k: cache[c][k] for k in keys} for c in fe.CONDITIONS}
    sender, receiver = fe.CachedAdapter(sources["clean"], spec), fe.CachedAdapter(None, spec)
    maps = sender.build_prefix_maps(sender.build_index())
    heads = {b: bucket[0] for b, bucket in maps.get(5, {}).items()}
    chunks = probe(sender, receiver, maps, sources, CHUNKS)
    if 32 - len(heads) != chunks["failures"] + chunks["fallback"]:
        raise ValueError("Bucket occupancy disagrees with embed")
    return {
        "coverage": len(heads) / 32, "heads": heads,
        "sel5": probe(sender, receiver, maps, sources, tuple(heads))["ber"] if heads else None,
        "chunks": chunks, "messages": probe(sender, receiver, maps, sources, MESSAGES),
    }
