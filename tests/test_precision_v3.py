"""V3 binds profiles to consumers, without relaxing the single-route v2 contract."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper

from xslim import make_onnx_model, plan_model
from xslim.policy import read_config


def projection(k=7, version=18):
    graph = h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"], name="proj")], "linear",
        [h.make_tensor_value_info("x", T.FLOAT, ["B", k])], [h.make_tensor_value_info("y", T.FLOAT, ["B", 5])],
        [numpy_helper.from_array(np.ones((k, 5), dtype=np.float32), "w")])
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", version)])


def config(default="dyn", **fields):
    return {"schema_version": 3, "precision_policy": {
        "profiles": {"dyn": {"mode": "dynamic_int8"}, "small": {"mode": "weight_only_int8"}},
        "default": default, **fields}}


class PlanningTest(unittest.TestCase):
    def test_target_is_measured_against_selected_not_declared_modes(self):
        self.assertEqual(plan_model(projection(version=12), config("fp32"))["target_opset"], 12)
        for source, target in ((12, 13), (18, 18), (26, 26)):
            self.assertEqual(plan_model(projection(version=source), config())["target_opset"], target)
        with self.assertRaisesRegex(ValueError, "OPSET"):
            plan_model(projection(version=27), config())
        for exact in (12, 27):
            with self.assertRaisesRegex(ValueError, "OPSET"):
                plan_model(projection(), {**config(), "model_parameters": {"opset": exact}})

    def test_explicit_opset_is_bound_even_if_unchanged(self):
        m = projection(version=12)
        explicit = {**config("fp32"), "model_parameters": {"opset": 12}}
        self.assertNotEqual(plan_model(m, config("fp32"))["digest"], plan_model(m, explicit)["digest"])
        self.assertEqual(make_onnx_model(m.graph).opset_import[0].version, 26)

    def test_recipe_apply_maps_a_single_route(self):
        from xslim.commands import execute
        with TemporaryDirectory() as td:
            f = Path(td) / "source.onnx"
            onnx.save(projection(), f)
            draft = execute(["recipe", "apply", "--recipe", "base/dynamic", "-i", str(f), "--policy-version", "3"])
            self.assertNotIn("int8_mode", draft["precision_policy"])
            self.assertEqual(plan_model(f, draft)["nodes"][0]["precision"], "dynamic_int8")

    def test_declared_aliases_do_not_weaken_locks(self):
        rule = {"id": "protect", "match": {"op_type": "MatMul"}, "use": "dyn", "locked": True}
        fixed = {"id": "override", "match": {"name": "proj"}, "use": "small"}
        with self.assertRaisesRegex(ValueError, "LOCK_CONFLICT"):
            plan_model(projection(), config(rules=[rule, fixed]))
        d = plan_model(projection(), config(rules=[rule]))["nodes"][0]
        self.assertEqual(d["allowed"], ["dyn"])
        self.assertTrue(d["locked"])

    def test_default_can_fall_back_but_rule_cannot(self):
        model = projection(66312)
        p = plan_model(model, config(fallback=["small", "fp32"]))
        self.assertEqual(p["nodes"][0]["precision"], "weight_only_int8")
        self.assertEqual(p["coverage"]["dynamic_int8"], 0)
        self.assertFalse(p["calibration_required"])
        explicit = {"id": "force", "match": {"name": "proj"}, "use": "dyn"}
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED"):
            plan_model(model, config(fallback=["small"], rules=[explicit]))

    def test_invalid_config_and_unknown_choices(self):
        for bad in (config("int8"), config(int8_mode="dynamic"), config(fallback=["unknown"]),
                    config(profiles={"dyn": {"mode": "dynamic_int8", "activation": {"dtype": "int8"}}}),
                    config(profiles={"dyn": {"mode": "weight_only_int8", "weight": {"symmetric": False}}}),
                    {**config(), "calibration_parameters": {"input_parameters": []}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_config(bad)

    def test_standard_only_and_constant_guards(self):
        m = projection()
        m.graph.node[0].domain = "private"
        with self.assertRaisesRegex(ValueError, "DOMAIN"):
            plan_model(m, config())
        m = projection()
        m.graph.input.append(h.make_tensor_value_info("w", T.FLOAT, [7, 5]))
        self.assertEqual(plan_model(m, config(fallback=["fp32"]))["nodes"][0]["precision"], "fp32")

    def test_placement_is_not_part_of_plan_identity(self):
        m = projection()
        a = plan_model(m, config())
        b = config()
        b["model_parameters"] = {"working_dir": "elsewhere", "output_prefix": "another"}
        b["precision_policy"]["profiles"]["dyn"]["weight"] = {"granularity": "per_channel"}
        self.assertEqual(a["digest"], plan_model(m, b)["digest"])
        b["precision_policy"]["profiles"]["dyn"]["weight"]["granularity"] = "per_tensor"
        self.assertNotEqual(a["digest"], plan_model(m, b)["digest"])

    def test_constant_weight_bytes_participate_in_source_identity(self):
        with TemporaryDirectory() as td:
            f = Path(td) / "projection.onnx"
            onnx.save_model(projection(), f, save_as_external_data=True, location="values", size_threshold=0)
            a = plan_model(f, config())
            (f.parent / "values").write_bytes(np.zeros((7, 5), np.float32).tobytes())
            self.assertNotEqual(a["digest"], plan_model(f, config())["digest"])
