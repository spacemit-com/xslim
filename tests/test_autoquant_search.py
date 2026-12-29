"""Search proposals use measured feedback and stay within the original seed's permissions."""
from copy import deepcopy
from math import inf
import unittest

from xslim.autoquant_search import proposals

PROFILES = {
    "tensor": {"mode": "dynamic_int8", "activation": {"granularity": "per_tensor"}},
    "rows": {"mode": "dynamic_int8", "activation": {"granularity": "per_token"}},
    "weight": {"mode": "weight_only_int8"},
}


def seed(*uses):
    return {"nodes": [
        {"group_id": f"g{i}", "use": name, "allowed": [*PROFILES, "fp32", "fp16", "preserve"], "locked": False}
        for i, name in enumerate(uses)
    ]}


def score(latency=10, *, loss=0, ok=True):
    return {"feasible": ok, "latency": latency, "loss": loss, "size": 100}


class ProposalSearch(unittest.TestCase):
    def test_global_feedback_changes_first_mixed_trial(self):
        # Speedup without a passing accuracy check must not displace the feasible seed.
        def first_partial(global_ok):
            trials = proposals(seed("fp32", "fp32"), ["tensor"], None, allow_mixed=False, profiles=PROFILES)
            self.assertEqual(next(trials), {})
            self.assertEqual(trials.send(score()), {"g0": "tensor", "g1": "tensor"})
            first = trials.send(score(5, ok=global_ok))
            second = trials.send(score(8))
            with self.assertRaises(StopIteration):
                trials.send(None)
            return first, second

        left, right = {"g0": "tensor"}, {"g1": "tensor"}
        self.assertEqual(first_partial(False), (left, right))
        self.assertEqual(first_partial(True), (right, left))

    def test_accumulates_winning_partial_edits_relative_to_seed(self):
        trials = proposals(seed("fp32", "fp32", "fp32"), ["tensor"], None, allow_mixed=True, profiles=PROFILES)
        next(trials)
        self.assertEqual(len(trials.send(score())), 3)
        self.assertEqual(trials.send(None), {"g0": "tensor"})
        self.assertEqual(trials.send(score(8)), {"g1": "tensor", "g2": "tensor"})
        self.assertEqual(trials.send(score(4, ok=False)), {"g0": "tensor", "g1": "tensor"})
        self.assertEqual(trials.send(score(6)), {"g0": "tensor", "g2": "tensor"})

    def test_mixing_is_about_algorithm_and_includes_uneditable_groups(self):
        plan = seed("tensor", "fp32", "fp32", "fp32")
        plan["nodes"][0]["locked"] = True
        plan["nodes"][1]["allowed"] = ["fp32", "rows", "weight"]
        initial = deepcopy(plan)
        for mixed in (False, True):
            trials = list(proposals(plan, ["rows", "weight"], ["g0", "g1"], allow_mixed=mixed, profiles=PROFILES))
            expected = [{}, {"g1": "rows"}]
            if mixed:
                expected.append({"g1": "weight"})
            self.assertEqual(trials, expected)
        self.assertEqual(plan, initial)
        fixed = list(proposals(plan, ["weight"], ["g1", "g2"], allow_mixed=False, profiles=PROFILES))
        self.assertEqual(fixed, [{}])

    def test_compatible_algorithm_change_handles_partial_eligibility(self):
        plan = seed("tensor", "tensor")
        plan["nodes"][1]["allowed"] = ["fp32", "tensor"]
        trials = list(proposals(plan, ["weight", "fp32"], None, allow_mixed=False, profiles=PROFILES))
        self.assertIn({"g0": "weight", "g1": "fp32"}, trials)
        self.assertNotIn({"g0": "weight"}, trials)

    def test_no_progress_failure_and_aliases_are_bounded(self):
        profiles = dict(PROFILES, alias=PROFILES["tensor"])
        plan = seed(*(["fp32"] * 17))
        for node in plan["nodes"]:
            node["allowed"].append("alias")
        trials = list(proposals(plan, ["fp32", "tensor", "alias", "preserve"], None,
                                allow_mixed=False, profiles=profiles))
        self.assertEqual(len(trials), 2 * 17)
        self.assertEqual(len({tuple(sorted(patch)) for patch in trials}), len(trials))
        self.assertTrue(all(set(patch.values()) <= {"tensor"} for patch in trials))
        self.assertEqual(list(proposals(plan, ["rows"], [], allow_mixed=True, profiles=profiles)), [{}])

    def test_infeasible_parent_improves_by_loss_until_feasible(self):
        trials = proposals(seed("fp32", "fp32"), ["tensor"], None, allow_mixed=False, profiles=PROFILES)
        next(trials)
        trials.send(score(inf, loss=.2, ok=False))
        self.assertEqual(trials.send(score(inf, loss=.1, ok=False)), {"g1": "tensor"})

    def test_performance_failure_prefers_faster_accuracy_qualified_candidate(self):
        # The evaluator only measures a candidate after accuracy and size pass.
        trials = proposals(seed("fp32", "fp32"), ["tensor"], None, allow_mixed=False, profiles=PROFILES)
        next(trials)
        trials.send(score(10, loss=0, ok=False))
        self.assertEqual(trials.send(score(5, loss=.01, ok=False)), {"g1": "tensor"})

    def test_floating_incumbent_still_explores_two_compressed_profiles(self):
        generator = proposals(seed("fp32", "fp32"), ["tensor", "weight"], None,
                              allow_mixed=True, profiles=PROFILES)
        seen = [next(generator)]
        try:
            while True:
                seen.append(generator.send(score(1 if len(seen) == 1 else 2)))
        except StopIteration:
            pass
        self.assertIn({"g0": "weight", "g1": "tensor"}, seen)
        self.assertIn({"g0": "tensor", "g1": "weight"}, seen)
