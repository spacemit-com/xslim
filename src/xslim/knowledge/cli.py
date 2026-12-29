"""Offline recipe and knowledge commands. The parent CLI owns the response envelope."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

from .catalog import ROUTES, builtin_recipes, expand_recipes, match_recipes, validate_recipe
from .store import KnowledgeStore


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _read(path):
    def unique(pairs):
        obj = {}
        for name, value in pairs:
            if name in obj:
                raise ValueError(f"Duplicate field {name}")
            obj[name] = value
        return obj

    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def _profile(args):
    if args.input:
        from xslim.precision import inspect_model

        return inspect_model(args.input)
    if not args.profile and not args.workspace:
        raise ValueError("Supply a profile, workspace or model")
    obj = _read(args.profile or Path(args.workspace) / "model_profile.json")
    return obj.get("result", obj)


def _recipe(argv):
    parser = _Parser(prog="xslim recipe", allow_abbrev=False)
    parser.add_argument("action", choices=("list", "inspect", "match", "apply", "validate"))
    parser.add_argument("id", nargs="?")
    parser.add_argument("--recipe", action="append", default=[])
    parser.add_argument("--recipe-file", action="append", default=[])
    parser.add_argument("--conv-weight-fraction", type=float)
    parser.add_argument("--route", choices=ROUTES)
    parser.add_argument("--capabilities", help="Comma-separated capability names")
    parser.add_argument("--policy-version", type=int, choices=(2, 3), default=2,
                        help="Emit a single-route policy v2 or mapped v3 profiles with recipe apply")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--profile")
    source.add_argument("--workspace")
    source.add_argument("-i", "--input")
    args = parser.parse_args(argv)
    builtins = {r["id"]: r for r in builtin_recipes()}
    requested = ([args.id] if args.id else []) + args.recipe
    selected = []
    for identity in requested:
        if identity not in builtins:
            raise ValueError(f"Unknown recipe {identity}")
        selected.append(builtins[identity])
    selected.extend(validate_recipe(_read(path)) for path in args.recipe_file)
    if args.conv_weight_fraction is not None:
        budgets = [r for r in selected if "conv_weight_fraction" in r["policy"]]
        if len(budgets) != 1 or args.action not in ("match", "apply"):
            raise ValueError("Use --conv-weight-fraction with one selected Conv budget recipe and match or apply")
        budgets[0]["policy"]["conv_weight_fraction"] = args.conv_weight_fraction
        validate_recipe(budgets[0])
    if args.action == "inspect":
        if len(selected) != 1:
            raise ValueError("Select one recipe")
        return selected[0]
    if args.action == "apply" and not selected:
        raise ValueError("Select a recipe to apply")
    selected = selected or list(builtins.values())
    if args.action in ("list", "validate"):
        return {"recipes": selected}
    data = _profile(args)
    caps = args.capabilities.split(",") if args.capabilities is not None else None
    if args.action == "match":
        return {"routes": {r: match_recipes(data, r, selected, capabilities=caps)
                           for r in ([args.route] if args.route else ROUTES)}}
    allowed = set(ROUTES)
    for recipe in selected:
        allowed.intersection_update(recipe["requirements"]["int8_modes"])
    if not args.route and len(allowed) != 1:
        raise ValueError("Choose one compatible INT8 route")
    route = args.route or allowed.pop()
    policy = expand_recipes(data, route, selected, capabilities=caps)
    if args.policy_version == 3:
        policy.pop("int8_mode")
        if route != "none":
            policy["profiles"] = {route: {"mode": route + "_int8"}}
            for item in [policy, *policy.get("rules", [])]:
                for key in ("default", "use"):
                    if item.get(key) == "int8":
                        item[key] = route
                for key in ("fallback", "allowed"):
                    if key in item:
                        item[key] = [route if t == "int8" else t for t in item[key]]
    return {"schema_version": args.policy_version, "precision_policy": policy}


def _knowledge(argv):
    parser = _Parser(prog="xslim knowledge", allow_abbrev=False)
    parser.add_argument("action", choices=("search", "show", "extract", "candidates", "validate", "export", "rollback"))
    parser.add_argument("--mode", default="shared_local", choices=("isolated", "shared_local", "project"))
    parser.add_argument("--project")
    parser.add_argument("--id")
    parser.add_argument("--event")
    parser.add_argument("--revision", type=int)
    parser.add_argument("--expected-revision", type=int)
    parser.add_argument("--output")
    parser.add_argument("--capabilities", help="Comma-separated capability names")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--query", help="Search bundled experience text")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--route", choices=ROUTES)
    for key in ("metric", "metric-name", "environment", "role", "pattern", "profile"):
        parser.add_argument("--" + key)
    args = parser.parse_args(argv)
    store = KnowledgeStore(args.mode, project=args.project)
    if args.action == "extract":
        if not args.event:
            raise ValueError("Supply a paired observation with --event")
        return store.record(_read(args.event))
    if args.action == "rollback":
        return store.rollback(args.id, args.revision, expected_revision=args.expected_revision)
    if args.action == "show":
        if args.history:
            return {"revisions": store.history(args.id)}
        return store.show(args.id)
    if args.action == "export":
        if not args.output:
            raise ValueError("Supply a new local directory with --output")
        return store.export(args.id, args.output)
    if args.action == "validate":
        resources = files("xslim.knowledge").joinpath("experience")
        files_found = sorted(f.name for f in resources.iterdir() if f.name.endswith(".md"))
        for name in files_found:
            body = resources.joinpath(name).read_text(encoding="utf-8")
            if not body.startswith("---\n") or "\nstatus: " not in body:
                raise ValueError(f"Invalid experience resource {name}")
        recipes = builtin_recipes()
        for r in recipes:
            for topic in r["evidence"]["experiences"]:
                for suffix in (".md", "_zh.md"):
                    if topic + suffix not in files_found:
                        raise ValueError(f"Missing bundled experience for {r['id']}: {topic}{suffix}")
        return {"experiences": files_found, "recipes": [r["id"] for r in recipes]}
    filters = dict(route=args.route, metric=args.metric, metric_name=args.metric_name, environment=args.environment)
    entries = store.search(**filters, pattern=args.pattern, role=args.role)
    if args.action == "candidates":
        return {"entries": [e for e in entries if e["status"] in ("observed", "recommended")]}
    result = {"entries": entries}
    if args.profile:
        data = _read(args.profile)
        caps = args.capabilities.split(",") if args.capabilities is not None else None
        result["recipes"] = store.suggest(data.get("result", data), capabilities=caps, **filters)
    if args.query:
        articles = files("xslim.knowledge").joinpath("experience")
        result["experiences"] = []
        for item in sorted(articles.iterdir(), key=lambda f: f.name):
            if not item.name.endswith(".md") or (args.lang == "zh") != item.name.endswith("_zh.md"):
                continue
            content = item.read_text(encoding="utf-8")
            if args.query.casefold() in content.casefold():
                result["experiences"].append({"id": item.name.removesuffix(".md").removesuffix("_zh"),
                                              "source": "bundled", "content": content})
    return result


def run(argv):
    """Parse commands without mutating global state or writing to stdout."""
    if not argv or argv[0] not in ("recipe", "knowledge"):
        raise ValueError("Expected recipe or knowledge")
    try:
        return (_recipe if argv[0] == "recipe" else _knowledge)(argv[1:])
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Invalid knowledge input: {exc}") from exc
