"""Structure roles, capability filters, drafts and local reuse."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xslim.knowledge import KnowledgeStore, builtin_recipes, expand_recipes, match_recipes, validate_recipe
from xslim.knowledge.cli import run
from test_knowledge import observation


def profile():
    return {"fingerprint": "c" * 64, "nodes": [{"id": f"n{i}"} for i in range(4)], "structure": {
        "matches": [{"pattern": "squeeze_excitation", "roles": {"gate": 1, "scale": 2}},
                    {"pattern": "squeeze_excitation", "roles": {"gate": 3, "scale": 0}}]}}


class TestRecipes(unittest.TestCase):
    def setUp(self):
        self.catalog = {r["id"]: r for r in builtin_recipes()}
        self.se = self.catalog["patterns/se-gate"]
        self.caps = ["fp16", "local_replay"]

    def test_hard_filters_and_missing_roles(self):
        p = profile()
        self.assertEqual("excluded", match_recipes(p, "dynamic", [self.se], capabilities=self.caps)[0]["state"])
        self.assertEqual("uncertain", match_recipes(p, "static", [self.se])[0]["state"])
        self.assertEqual("excluded", match_recipes(p, "static", [self.se], capabilities=[])[0]["state"])
        for case in p["structure"]["matches"]:
            case["roles"].pop("scale")
        self.assertEqual("excluded", match_recipes(p, "static", [self.se], capabilities=self.caps)[0]["state"])

    def test_expansion_uses_original_graph_roles_no_locks_and_no_mutation(self):
        p, r = profile(), copy.deepcopy(self.se)
        plan = expand_recipes(p, "static", [self.catalog["base/static"], r], capabilities=self.caps)
        self.assertEqual("static", plan["int8_mode"])
        self.assertEqual("int8", plan["default"])
        self.assertEqual(["n1", "n3"], [item["match"]["node_id"] for item in plan["rules"]])
        self.assertFalse(any(item.get("locked") for item in plan["rules"]))
        self.assertEqual(p, profile())
        self.assertEqual(r, self.se)
        with self.assertRaises(ValueError):
            expand_recipes(p, "dynamic", [self.se], capabilities=self.caps)
        p["structure"]["matches"][0]["roles"]["gate"] = -1
        with self.assertRaises(ValueError):
            expand_recipes(p, "static", [self.se], capabilities=self.caps)

    def test_conflict_and_explicitly_disabled_experiments(self):
        other = copy.deepcopy(self.se)
        other["id"] = "patterns/alternate"
        other["policy"]["rules"][0]["use"] = "fp32"
        with self.assertRaisesRegex(ValueError, "CONFLICT"):
            expand_recipes(profile(), "static", [self.se, other], capabilities=self.caps)
        for change in ("command", "locked", "action", "duplicate", "bool"):
            bad = copy.deepcopy(self.se)
            if change == "command":
                bad["command"] = "echo bad"
            elif change == "action":
                bad["tuning"]["experiments"][0]["action"] = "run_script"
            elif change == "duplicate":
                bad["policy"]["rules"] *= 2
            elif change == "bool":
                bad["schema_version"] = True
            else:
                bad["policy"]["rules"][0]["locked"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_recipe(bad)

    def test_local_recommendations_require_matching_evidence_and_real_roles(self):
        with tempfile.TemporaryDirectory() as temp:
            s = KnowledgeStore(home=temp)
            query = dict(route="static", metric="numeric", metric_name="nmse", environment="private-machine+ep-a",
                         capabilities=["fp16"])
            s.record(observation())
            self.assertEqual([], s.suggest(profile(), **query))
            s.record(observation("2", "b"))
            self.assertEqual([], s.suggest(profile(), **dict(query, metric="task")))
            self.assertEqual([], s.suggest(profile(), **dict(query, capabilities=None)))
            self.assertEqual([], s.suggest({"structure": {"matches": []}}, **query))
            recommendation = s.suggest(profile(), **query)[0]
            self.assertEqual("draft", recommendation["status"])
            self.assertEqual("fp16", recommendation["policy"]["rules"][0]["use"])
            self.assertEqual(2, len(expand_recipes(profile(), "static", [recommendation], capabilities=["fp16"])["rules"]))
            s.record(observation("3", "c", 1.2))
            self.assertEqual([], s.suggest(profile(), **query))

    def test_cli_expands_readonly_resources(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"XSLIM_KNOWLEDGE_HOME": folder}):
            path = Path(folder) / "model_profile.json"
            path.write_text(json.dumps(profile()))
            response = run(["recipe", "apply", "--workspace", folder, "--route", "static",
                            "--recipe", "patterns/se-gate", "--capabilities", "local_replay,fp16"])
            self.assertEqual("fp16", response["precision_policy"]["rules"][0]["use"])
            self.assertEqual([path], list(Path(folder).iterdir()))
            self.assertIn("patterns/se-gate", [r["id"] for r in run(["recipe", "list"])["recipes"]])
            self.assertIn("experiences", run(["knowledge", "validate"]))

    def test_weight_budget_counts_only_eligible_convs_and_preserves_tie_order(self):
        recipe = self.catalog["base/conv-budget"]
        p = profile()
        for n, size in zip(p["nodes"], (1, 4, 4, 0)):
            n.update(op_type="Conv", conv_weight_elements=size)
        original = copy.deepcopy(p)
        cfg = expand_recipes(p, "static", [recipe], capabilities=self.caps)
        self.assertEqual(cfg["default"], "fp16")
        self.assertEqual([r["match"]["node_id"] for r in cfg["rules"]], ["n1"])
        recipe["policy"]["conv_weight_fraction"] = .55
        self.assertEqual([r["match"]["node_id"] for r in
                          expand_recipes(p, "static", [recipe], capabilities=self.caps)["rules"]], ["n1", "n2"])
        self.assertEqual(p, original)
        with self.assertRaisesRegex(ValueError, "excluded"):
            expand_recipes(profile(), "static", [recipe], capabilities=self.caps)
        with self.assertRaisesRegex(ValueError, "excluded"):
            expand_recipes(p, "dynamic", [recipe], capabilities=self.caps)
        for invalid in [0, 1.01, float("nan"), True]:
            recipe["policy"]["conv_weight_fraction"] = invalid
            with self.assertRaises(ValueError):
                validate_recipe(recipe)


    def test_registered_experiences_can_be_found_from_every_recipe_in_both_languages(self):
        from importlib.resources import files

        articles = files("xslim.knowledge").joinpath("experience")
        for recipe in self.catalog.values():
            for article in recipe["evidence"]["experiences"]:
                for suffix in (".md", "_zh.md"):
                    self.assertTrue(articles.joinpath(article + suffix).is_file(), article)
        for lang in ("en", "zh"):
            result = run(["knowledge", "search", "--mode", "isolated", "--lang", lang, "--query", "conv-budget"])
            self.assertIn("conv-weight-budget", {x["id"] for x in result["experiences"]})

    def test_cli_budget_override_does_not_rewrite_packaged_policy(self):
        with tempfile.TemporaryDirectory() as root:
            p = profile()
            for node in p["nodes"]:
                node.update(op_type="Conv", conv_weight_elements=5)
            file = Path(root) / "profile.json"
            file.write_text(json.dumps(p))
            args = ["recipe", "apply", "--profile", str(file), "--recipe", "base/conv-budget",
                    "--capabilities", "fp16"]
            self.assertEqual(3, len(run(args + ["--conv-weight-fraction", ".75"])["precision_policy"]["rules"]))
            self.assertEqual(2, len(run(args)["precision_policy"]["rules"]))
            with self.assertRaises(ValueError):
                run(args + ["--conv-weight-fraction", "nan"])


    def test_exact_conv_weight_fraction_stops_at_the_boundary(self):
        p = {"nodes": [{"id": "a", "op_type": "Conv", "conv_weight_elements": 55},
                       {"id": "b", "op_type": "Conv", "conv_weight_elements": 45}]}
        recipe = self.catalog["base/conv-budget"]
        for fraction, expected in [(.54999, 1), (.55, 1), (.55001, 2)]:
            recipe["policy"]["conv_weight_fraction"] = fraction
            result = expand_recipes(p, "static", [recipe], capabilities=self.caps)
            self.assertEqual(len(result["rules"]), expected)
