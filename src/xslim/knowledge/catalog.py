"""Versioned, declarative recipes. Matching never edits a user policy or executes a trial."""

import hashlib
import json
import re
from importlib.resources import files

ROUTES = ("static", "dynamic", "none")
PRECISIONS = frozenset(("int8", "fp16", "fp32"))
# Only known structural roles may be transferred out of a project.
ROLES = {
    "squeeze_excitation": ("pool", "reduce", "activation", "expand", "gate", "scale"),
    "depthwise_conv": ("conv", "depthwise", "depthwise_conv"),
    "residual_add": ("add", "merge"),
    "self_attention": ("q_projection", "k_projection", "v_projection", "attention_score", "attention_scale",
                       "attention_mask", "softmax", "attention_value", "output_projection"),
}


def _fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() or obj.keys() - set(required) - set(optional):
        raise ValueError(f"Expected recipe fields {required}, optional {optional}")


def _items(value, *, choices=None, empty=False):
    if (not isinstance(value, list) or not (empty or value) or
            any(not isinstance(item, str) or not item for item in value) or len(value) != len(set(value))):
        raise ValueError("Expected unique recipe strings")
    if choices is not None and not set(value) <= set(choices):
        raise ValueError("Invalid recipe choices")
    return value


def _validate_experiment(experiment, roles, routes):
    _fields(experiment, ("action", "when", "role", "selection", "candidates"))
    if (experiment["action"] != "search_calibration" or routes != ["static"] or
            experiment["when"] not in ("gate_activation_sensitive", "activation_sensitive", "interaction_sensitive") or
            experiment["role"] not in roles or experiment["selection"] not in ("tensor", "operator", "block")):
        raise ValueError("Unsupported recipe experiment")
    if not isinstance(experiment["candidates"], list) or not experiment["candidates"]:
        raise ValueError("Missing candidates")
    for c in experiment["candidates"]:
        if isinstance(c, dict) and c.get("method") == "percentile":
            _fields(c, ("method", "value"))
            if type(c["value"]) not in (int, float) or not 0.99 <= c["value"] <= 1:
                raise ValueError("Invalid percentile")
        else:
            _fields(c, ("method",))
            if c["method"] not in ("default", "minmax", "kl", "mse"):
                raise ValueError("Unsupported calibration method")


def validate_recipe(recipe):
    """Reject undeclared operations, route changes, locks and opaque action payloads."""
    _fields(recipe, ("schema_version", "id", "version", "kind", "status", "metadata", "match",
                     "requirements", "policy", "tuning", "evidence"))
    if type(recipe["schema_version"]) is not int or recipe["schema_version"] != 1:
        raise ValueError("Expected recipe schema 1")
    if (not isinstance(recipe["id"], str) or not re.fullmatch(r"[a-z][a-z0-9_-]*/[a-z0-9_-]+", recipe["id"]) or
            not isinstance(recipe["version"], str) or not re.fullmatch(r"\d+\.\d+\.\d+", recipe["version"])):
        raise ValueError("Invalid recipe identifier or version")
    if recipe["kind"] not in ("base", "pattern", "model") or recipe["status"] not in (
            "draft", "validated", "stable", "deprecated"):
        raise ValueError("Invalid recipe kind or status")
    metadata = recipe["metadata"]
    _fields(metadata, ("title", "tags"))
    if not isinstance(metadata["title"], str) or not metadata["title"].strip():
        raise ValueError("Missing recipe title")
    _items(metadata["tags"])
    _fields(recipe["evidence"], ("experiences", "evaluations"))
    for values in recipe["evidence"].values():
        _items(values, empty=True)
    if recipe["status"] in ("validated", "stable") and not recipe["evidence"]["evaluations"]:
        raise ValueError("Reviewed recipes require evaluation references")
    req = recipe["requirements"]
    _fields(req, ("int8_modes", "capabilities"))
    routes = _items(req["int8_modes"], choices=ROUTES)
    _items(req["capabilities"], empty=True)
    precisions = PRECISIONS - {"int8"} if "none" in routes else PRECISIONS
    policy, match = recipe["policy"], recipe["match"]
    if recipe["kind"] == "base":
        _fields(match, ())
        _fields(policy, ("default",), ("fallback", "conv_weight_fraction"))
        if "conv_weight_fraction" in policy:
            fraction = policy["conv_weight_fraction"]
            if (routes != ["static"] or policy["default"] == "int8" or type(fraction) not in (int, float)
                    or not 0 < fraction <= 1):
                raise ValueError("Expected a static route, floating default and conv_weight_fraction in (0, 1]")
        _items([policy["default"]], choices=precisions)
        if "fallback" in policy:
            _items(policy["fallback"], choices=precisions)
        roles = []
    else:
        _fields(match, ("pattern", "roles"))
        if not isinstance(match["pattern"], str) or match["pattern"] not in ROLES:
            raise ValueError("Unknown structural pattern")
        roles = _items(match["roles"], choices=ROLES[match["pattern"]])
        _fields(policy, ("rules",))
        if not isinstance(policy["rules"], list) or not policy["rules"]:
            raise ValueError("Expected at least one role rule")
        seen = set()
        for rule in policy["rules"]:
            _fields(rule, ("role", "use"), ("allowed",))
            if rule["role"] not in roles or rule["role"] in seen:
                raise ValueError("Expected a unique declared role")
            seen.add(rule["role"])
            if rule["use"] not in _items(rule.get("allowed", [rule["use"]]), choices=precisions):
                raise ValueError("Disallowed recipe precision")
    _fields(recipe["tuning"], ("experiments",))
    if not isinstance(recipe["tuning"]["experiments"], list):
        raise ValueError("Expected a list of experiments")
    for experiment in recipe["tuning"]["experiments"]:
        _validate_experiment(experiment, roles, routes)
    return recipe


def builtin_recipes():
    """Load fresh objects so callers cannot mutate the next invocation."""
    resources = files(__package__).joinpath("recipes")
    return [validate_recipe(json.loads(f.read_text(encoding="utf-8")))
            for f in sorted(resources.iterdir(), key=lambda path: path.name) if f.name.endswith(".json")]


def make_draft(entry):
    pattern, role, route = entry["pattern"], entry["role"], entry["route"]
    use, previous = entry["use"], entry["previous"]
    required = ["fp16"] if "fp16" in (previous, use) else []
    return validate_recipe({
        "schema_version": 1, "id": f"local/{pattern}-{role}-{previous}-{use}-{route}", "kind": "pattern",
        "version": "0.1.0", "status": "draft",
        "metadata": {"title": f"Compare {previous} and {use} for {pattern} / {role}",
                     "tags": [pattern, entry["metric"]]},
        "match": {"pattern": pattern, "roles": [role]},
        "requirements": {"int8_modes": [route], "capabilities": required},
        "policy": {"rules": [{"role": role, "use": use, "allowed": [previous, use]}]},
        "tuning": {"experiments": []}, "evidence": {"experiences": [], "evaluations": []},
    })


def _bindings(profile, match):
    if not match:
        return []
    nodes = profile.get("nodes", [])
    bound = []
    for item in profile.get("structure", {}).get("matches", []):
        if item.get("pattern") != match["pattern"]:
            continue
        roles = item["roles"]
        if not set(match["roles"]) <= roles.keys():
            continue
        binding = {}
        for role in match["roles"]:
            index = roles[role]
            if type(index) is not int or not 0 <= index < len(nodes):
                raise ValueError("Invalid role index in model profile")
            node_id = nodes[index].get("id")
            if not isinstance(node_id, str) or not node_id:
                raise ValueError("Invalid node id in model profile")
            binding[role] = node_id
        bound.append(binding)
    return bound


def _budgeted_convs(profile, fraction):
    """Rank immutable Conv weights by elements, preserving source order for ties."""
    eligible = [(node["id"], node["conv_weight_elements"]) for node in profile.get("nodes", [])
                if node.get("op_type") == "Conv" and node.get("domain", "") in ("", "ai.onnx")
                and type(node.get("conv_weight_elements")) is int and node["conv_weight_elements"] > 0]
    total = sum(count for _, count in eligible)
    selected, covered = [], 0
    for key, count in sorted(eligible, key=lambda pair: -pair[1]):
        selected.append({"conv": key})
        covered += count
        if covered / total >= fraction:
            break
    return selected


def match_recipes(profile, route, recipes=None, *, capabilities=None):
    """Return reasons and concrete role bindings. Unknown capabilities require preflight."""
    if route not in ROUTES or not isinstance(profile, dict):
        raise ValueError("Expected route and model profile")
    results = []
    for recipe in builtin_recipes() if recipes is None else recipes:
        validate_recipe(recipe)
        req = recipe["requirements"]
        fraction = recipe["policy"].get("conv_weight_fraction")
        bindings = _budgeted_convs(profile, fraction) if fraction is not None else _bindings(profile, recipe["match"])
        missing = sorted(set(req["capabilities"]) - set(capabilities or []))
        reasons = []
        if recipe["status"] == "deprecated":
            reasons.append("deprecated")
        if route not in req["int8_modes"]:
            reasons.append("route")
        if (recipe["match"] or fraction is not None) and not bindings:
            reasons.append("structure")
        if missing and capabilities is not None:
            reasons.append("capabilities")
        state = "excluded" if reasons else "uncertain" if missing else "matched"
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        results.append({"id": recipe["id"], "version": recipe["version"], "digest": digest,
                        "status": recipe["status"], "state": state, "reasons": reasons,
                        "missing_capabilities": missing, "bindings": bindings})
    return sorted(results, key=lambda item: (("matched", "uncertain", "excluded").index(item["state"]),
                                             item["status"] != "stable", -len(item["bindings"]), item["id"]))


def expand_recipes(profile, route, recipes, *, capabilities=None):
    """Return a new policy draft. The planner still checks node eligibility and user constraints."""
    recipes = list(recipes)
    if not recipes or len({r["id"] for r in recipes}) != len(recipes):
        raise ValueError("Expected one or more distinct recipes")
    results = match_recipes(profile, route, recipes, capabilities=capabilities)
    for result in results:
        if result["state"] != "matched":
            raise ValueError(f"Recipe {result['id']} is {result['state']}: {result['reasons']} "
                             f"{result['missing_capabilities']}")
    by_id = {r["id"]: r for r in results}
    bases = [r for r in recipes if r["kind"] == "base"]
    if len(bases) > 1:
        raise ValueError("RECIPE_CONFLICT: multiple base recipes")
    policy = {"int8_mode": route, "default": "fp32"}
    decisions = {}
    if bases:
        policy.update(bases[0]["policy"])
        if policy.pop("conv_weight_fraction", None) is not None:
            for binding in by_id[bases[0]["id"]]["bindings"]:
                decisions[binding["conv"]] = -1, {"use": "int8"}
    for rank, kind in enumerate(("pattern", "model")):
        for recipe in sorted((r for r in recipes if r["kind"] == kind), key=lambda r: r["id"]):
            for binding in by_id[recipe["id"]]["bindings"]:
                for rule in recipe["policy"]["rules"]:
                    target = binding[rule["role"]]
                    proposed = {"use": rule["use"]}
                    if "allowed" in rule:
                        proposed["allowed"] = list(rule["allowed"])
                    if target in decisions and decisions[target][0] == rank and decisions[target][1] != proposed:
                        raise ValueError(f"RECIPE_CONFLICT: node {target}")
                    decisions[target] = rank, proposed
    if decisions:
        policy["rules"] = [{"id": f"recipe_{i}", "match": {"node_id": node}, **value}
                           for i, (node, (_, value)) in enumerate(sorted(decisions.items()))]
    return policy
