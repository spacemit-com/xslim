"""Bounded, feedback-driven mixed-precision proposals on an authorized v3 plan."""
from collections import deque

from .precision import digest
from .precision_v3 import FLOAT_MODES, QUANT_MODES


def _blocks(count):
    """Compare siblings against one incumbent, then refine each coordinate once."""
    yield ((0, count),)
    pending = deque([(0, count)])
    while pending:
        start, end = pending.popleft()
        if end - start > 1:
            mid = (start + end) // 2
            children = ((start, mid), (mid, end))
            yield children
            pending.extend(children)
    for i in range(count):
        yield ((i, i + 1),)


def _rank(result):
    # Only trials passing size and accuracy are timed. For untimed trials
    # latency is infinite, so loss drives the next edit until one qualifies.
    return not result["feasible"], result["latency"], result["loss"], result["size"]


def proposals(plan, tokens, groups, *, allow_mixed, profiles):
    """Yield seed-relative edits. Send measured feedback or None for a failed trial.

    Start with global alternatives, then search successively smaller topological
    blocks. A block can also revert to its seed assignments. The caller bounds
    the number of conversions and owns all measurement and acceptance decisions.
    """
    result = yield {}
    best = _rank(result) if result is not None else None
    modes = {name: name for name in FLOAT_MODES}
    modes.update({name: p["mode"] for name, p in profiles.items()})
    # Different names may resolve to identical profiles. Both fp32 and preserve
    # leave eligible source ports unchanged, so avoid repeating that conversion.
    identity = {"fp32": "fp32", "preserve": "fp32", "fp16": "fp16"}
    identity.update({name: digest(p) for name, p in profiles.items()})
    scope = None if groups is None else set(groups)
    seed = {n["group_id"]: n["use"] for n in plan["nodes"]}
    allowed = {n["group_id"]: n["allowed"] for n in plan["nodes"]
               if not n["locked"] and (scope is None or n["group_id"] in scope)}
    if not allow_mixed:
        # A pinned INT8 group rules out every other algorithm for this run.
        pinned = {modes[seed[g]] for g in seed.keys() - allowed.keys()} & set(QUANT_MODES)
        if pinned:
            tokens = [t for t in tokens if modes[t] in pinned or t in FLOAT_MODES]
    editable = [g for g in allowed if any(t in allowed[g] and identity[t] != identity[seed[g]] for t in tokens)]
    if not editable:
        return

    def edit(base, block, token):
        patch = base.copy()
        switch = not allow_mixed and len(block) == len(editable) and modes.get(token) in QUANT_MODES
        for group in block:
            use = token
            if token is not None and token not in allowed[group]:
                # A global algorithm switch can leave an unsupported group
                # floating only when a floating exit is explicitly permitted.
                previous = modes[seed[group]]
                if not switch or previous not in QUANT_MODES or previous == modes[token]:
                    continue
                use = next((t for t in tokens if t in FLOAT_MODES and t in allowed[group]), None)
                if use is None:
                    return None
            if use is None or identity[use] == identity[seed[group]]:
                patch.pop(group, None)
            else:
                patch[group] = use
        if not allow_mixed:
            active = {modes[patch.get(g, original)] for g, original in seed.items()}
            if len(active.intersection(QUANT_MODES)) > 1:
                return None
        return patch

    incumbent = {}
    best_quantized = None
    alternate = None
    seen = {digest({})}
    def rounds():
        for blocks in _blocks(len(editable)):
            yield incumbent, blocks
            # A floating control can win all uniform comparisons. Still explore
            # combinations of low-precision profiles in both halves of the graph.
            if (len(blocks) == 2 and blocks[0][0] == 0 and blocks[-1][1] == len(editable)
                    and alternate and not any(modes[incumbent.get(g, seed[g])] in QUANT_MODES for g in editable)):
                yield alternate, blocks

    for base, blocks in rounds():
        for start, end in blocks:
            block = editable[start:end]
            for token in (*tokens, None):
                candidate = edit(base, block, token)
                if candidate is None:
                    continue
                signature = digest({g: identity[t] for g, t in candidate.items()})
                if signature in seen:
                    continue
                seen.add(signature)
                result = yield candidate.copy()
                if result is not None:
                    rank = _rank(result)
                    if (len(block) == len(editable) and token in profiles
                            and (best_quantized is None or rank < best_quantized)):
                        best_quantized, alternate = rank, candidate
                    if best is None or rank < best:
                        best, incumbent = rank, candidate


def domain_proposals(stream, plan, profiles, initial, search):
    """Compare domain variants within a precision proposal, then feed its best result back."""
    from itertools import combinations
    from .domain_propagation import DOMAIN_KINDS

    kinds = {"Relu": "relu", "Clip": "relu6", "Add": "residual"}
    edits = next(stream)
    while True:
        possible = {kinds[n["op_type"]] for n in plan["nodes"]
                    if n["op_type"] in kinds and not n["locked"]
                    and profiles.get(edits.get(n["group_id"], n["use"]), {}).get("mode") == "static_int8"}
        axes = [k for k in search if k in possible]
        best = yield edits, initial
        for count in range(1, len(axes) + 1):
            for flips in combinations(axes, count):
                chosen = set(initial).symmetric_difference(flips)
                result = yield edits, tuple(k for k in DOMAIN_KINDS if k in chosen)
                if result is not None and (best is None or _rank(result) < _rank(best)):
                    best = result
        try:
            edits = stream.send(best)
        except StopIteration:
            return
