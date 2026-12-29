"""File and sidecar integrity, including bounded in-memory planning and streamed weights."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from xslim import model_io


def model(w, *, attribute=False):
    source = nh.from_array(w, 'w')
    nodes = [h.make_node("Constant", [], ["w"], value=source)] if attribute else []
    nodes.append(h.make_node("MatMul", ["x", "w"], ["y"], name="project"))
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, w.shape[0]])],
                         [h.make_tensor_value_info("y", T.FLOAT, [1, w.shape[1]])], [] if attribute else [source])
    graph.doc_string = "source annotation"
    return h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)])


class ModelIOTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.src = self.root / 'input.onnx'
        self.out = self.root / 'output.onnx'
        self.w = np.arange(80, dtype=np.float32).reshape(20, 4)
        self.model = model(self.w)
        self.data = self.root / 'weights.bin'
        onnx.save_model(model(self.w), self.src, save_as_external_data=True, location=self.data.name, size_threshold=0)

    def test_constant_attribute_and_hardlink_are_protected(self):
        path = self.root / "attr.onnx"
        plan = self.out.with_suffix(".plan.json")
        onnx.save_model(model(self.w, attribute=True), path, save_as_external_data=True, convert_attribute=True,
                        location=plan.name, size_threshold=0)
        original = plan.read_bytes()
        alias = self.root / "same"
        os.link(plan, alias)
        for dest in (plan, alias, path):
            with self.subTest(dest=dest.name), self.assertRaisesRegex(ValueError, "aliases"):
                model_io.guard_outputs(path, [self.out, dest])
        self.assertEqual(plan.read_bytes(), original)
        self.assertFalse(self.out.exists())

    def test_guard_visits_nested_graph_function_and_sparse_tensor(self):
        nested = self.model.graph.node.add(op_type='If')
        subgraph = nested.attribute.add(name='then_branch', type=onnx.AttributeProto.GRAPH).g
        fn = self.model.functions.add(name='Custom', domain='example')
        const = fn.node.add(op_type='Constant').attribute.add(name='value', type=onnx.AttributeProto.TENSOR).t
        sparse = self.model.graph.sparse_initializer.add()
        for i, t in enumerate([subgraph.initializer.add(), const, sparse.values, sparse.indices]):
            t.CopyFrom(nh.from_array(np.array([1], dtype=np.int64), f"a{i}"))
            onnx.external_data_helper.set_external_data(t, f"data-{i}")
            t.ClearField("raw_data")
        self.src.write_bytes(self.model.SerializeToString())
        self.assertEqual(set(model_io.external_data_paths(self.src)), {self.root / f'data-{i}' for i in range(4)})

    def test_size_uses_reference_range_and_fails_before_materialization(self):
        header = model_io.read_header(self.src)
        self.data.write_bytes(b'prefix' + self.data.read_bytes() + b'extra' * 300)
        t = header.graph.initializer[0]
        next(v for v in t.external_data if v.key == 'offset').value = '6'
        self.src.write_bytes(header.SerializeToString())
        with patch.object(model_io, 'INLINE_LIMIT', self.src.stat().st_size + self.w.nbytes + 8):
            self.assertFalse(model_io.is_large_model(self.src))
            np.testing.assert_array_equal(nh.to_array(model_io.read_model(self.src).graph.initializer[0]), self.w)
        with patch.object(model_io, 'INLINE_LIMIT', self.w.nbytes), patch.object(
                onnx.external_data_helper, 'load_external_data_for_tensor', side_effect=AssertionError('read weights')):
            self.assertTrue(model_io.is_large_model(self.src))
            with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_MODEL'):
                model_io.read_model(self.src)

    def test_repack_streams_exact_slices_and_preserves_model(self):
        header = model_io.read_header(self.src)
        self.data.write_bytes(b'prefix' + self.data.read_bytes() + b'extra')
        next(v for v in header.graph.initializer[0].external_data if v.key == 'offset').value = '6'
        self.src.write_bytes(header.SerializeToString())
        fingerprint = model_io.external_fingerprint(self.src, header)
        before = self.data.read_bytes()
        with patch.object(model_io, "INLINE_LIMIT", self.w.nbytes), patch.object(
                onnx.external_data_helper, 'load_external_data_for_tensor', side_effect=AssertionError('read weights')):
            report = model_io.repack_model(self.src, self.out)
        self.assertEqual(Path(report['external_data']).read_bytes(), self.w.tobytes())
        self.assertEqual(self.data.read_bytes(), before)
        np.testing.assert_array_equal(nh.to_array(onnx.load(self.out).graph.initializer[0]), self.w)
        self.assertEqual(onnx.load(self.out).graph.doc_string, self.model.graph.doc_string)
        self.data.write_bytes(before[:-1] + b'x')
        self.assertEqual(model_io.external_fingerprint(self.src, header), fingerprint)
        self.data.write_bytes(before[:10] + b'x' + before[11:])
        self.assertNotEqual(model_io.external_fingerprint(self.src, header), fingerprint)

    def test_invalid_external_spans_do_not_publish(self):
        self.data.write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'length|range|bounds'):
            model_io.repack_model(self.src, self.out, external_data='external')
        self.assertFalse(self.out.exists())
        self.assertFalse(Path(str(self.out) + '.data').exists())

    def test_no_stale_sidecar_reuse_or_partial_graph(self):
        stale = Path(str(self.out) + '.data')
        stale.write_bytes(b'old weights')
        original = self.model.SerializeToString()
        with self.assertRaises(FileExistsError):
            model_io.save_model(self.model, self.out, external_data='external')
        self.assertEqual(stale.read_bytes(), b'old weights')
        self.assertEqual(original, self.model.SerializeToString())
        self.assertFalse(self.out.exists())
        report = model_io.save_model(self.model, self.out, external_data='inline')
        self.assertIsNone(report['external_data'])
        self.assertEqual(report['graph_bytes'], self.out.stat().st_size)
        self.assertEqual(report['external_bytes'], 0)
        self.assertEqual(onnx.load(self.out), self.model)
        self.assertEqual(stale.read_bytes(), b'old weights')

    def test_failed_publication_preserves_previous_outputs(self):
        info = self.out.with_suffix('.plan.json')
        info.write_bytes(b'old info')
        self.out.write_bytes(b'old graph')
        replace = os.replace

        def reject_graph(src, dst):
            if Path(dst) == self.out:
                raise OSError("simulated graph failure")
            return replace(src, dst)
        with patch.object(os, 'replace', side_effect=reject_graph), self.assertRaisesRegex(OSError, "simulated"):
            model_io.save_model(self.model, self.out, external_data=True, attachments={info: b'new info'})
        self.assertEqual(self.out.read_bytes(), b'old graph')
        self.assertEqual(info.read_bytes(), b'old info')
        self.assertFalse(Path(str(self.out) + '.data').exists())

    def test_streaming_projection_matches_in_memory_with_shared_weights(self):
        from xslim import plan_model
        from xslim.mixed import apply_plan
        from xslim.evaluator import _session

        w = np.linspace(-1., 1., 20, dtype=np.float32).reshape(4, 5)
        source = model(w)
        self.src.unlink()
        for name in ("token", "compact", "fp"):
            source.graph.node.append(h.make_node("MatMul", ["x", "w"], [name], name=name))
            source.graph.output.append(h.make_tensor_value_info(name, T.FLOAT, [1, 5]))
        source.graph.input.append(h.make_tensor_value_info('u', T.FLOAT, [1, 5]))
        source.graph.output.append(h.make_tensor_value_info('gemm', T.FLOAT, [1, 4]))
        source.graph.node.append(h.make_node("Gemm", ["u", "w"], ["gemm"], name="g", transB=1))
        onnx.save_model(source, self.src, save_as_external_data=True, location="packed", size_threshold=0)
        cfg = {"schema_version": 3, "precision_policy": {
            "default": "dyn",
            "profiles": {"dyn": {"mode": "dynamic_int8"},
                         "rows": {"mode": "dynamic_int8", "activation": {"granularity": "per_token"}},
                         "small": {"mode": "weight_only_int8"}},
            "rules": [{"id": name, "match": {"name": name}, "use": mode} for name, mode in
                      [("token", "rows"), ("compact", "small"), ("fp", "fp32")]]}}
        eager = model_io.read_model(self.src)
        plan = plan_model(eager, cfg)
        expected, _ = apply_plan(eager, plan, cfg)
        header = model_io.read_header(self.src)
        # Force a block split *inside* a row, including transposed Gemm.
        with patch.object(model_io, '_BLOCK_BYTES', 12), model_io.external_weights(self.src, self.out) as stream:
            streamed, report = apply_plan(header, plan, cfg, external=stream)
            model_io.save_model(streamed, self.out, source=self.src, external=stream)
        self.assertEqual(report["storage"]["int8_code_tensors"], 2)
        self.assertTrue(model_io.has_external_data(model_io.read_header(self.out)))
        actual = model_io.read_model(self.out)
        self.assertEqual(actual.graph.node, expected.graph.node)
        self.assertEqual(len(actual.graph.initializer), len(expected.graph.initializer))
        for left, right in zip(actual.graph.initializer, expected.graph.initializer, strict=True):
            self.assertEqual(left.name, right.name)
            np.testing.assert_array_equal(nh.to_array(left), nh.to_array(right))
        x = np.array([[1, 2, -4, .5]], np.float32)
        result = _session(self.out, {}).run(None, {"x": x, "u": np.ones((1, 5), np.float32)})
        np.testing.assert_allclose(result[3], x @ w, rtol=1e-6, atol=1e-6)

    def test_typed_initializer_and_metadata_roundtrip(self):
        tensor = self.model.graph.initializer[0]
        tensor.CopyFrom(h.make_tensor("w", T.FLOAT, self.w.shape, self.w.ravel().tolist()))
        tensor.doc_string = "tensor metadata"
        snapshot = self.model.SerializeToString()
        output = model_io.save_model(self.model, self.out, external_data=True)
        self.assertEqual(Path(output['external_data']).read_bytes(), self.w.tobytes())
        restored = model_io.read_model(self.out).graph.initializer[0]
        np.testing.assert_array_equal(nh.to_array(restored), self.w)
        self.assertEqual(restored.doc_string, tensor.doc_string)
        self.assertEqual(self.model.SerializeToString(), snapshot)

    def test_convert_model_large_source_lazily_and_keep_retained_weights(self):
        from xslim.mixed import convert_model

        w = np.arange(6000, dtype=np.float32).reshape(100, 60)
        source = model(w, attribute=True)
        source.graph.node[0].name = "const"
        source.graph.node.extend([h.make_node("MatMul", ["x", "w"], ["z"], name="keep")])
        source.graph.output.append(h.make_tensor_value_info("z", T.FLOAT, [1, 60]))
        # Attribute tensor names have no graph scope. Model the same file and tensor
        # names in input/output directories without confusing the two storage bases.
        source.graph.node[0].attribute[0].t.name = "__xs_1_weight"
        original = self.root / "output.onnx.data"
        onnx.save_model(source, self.src, save_as_external_data=True, location=original.name,
                        convert_attribute=True, size_threshold=0)
        cfg = {"schema_version": 3, "precision_policy": {
            "default": "fp32", "profiles": {"selected": {"mode": "dynamic_int8"}},
            "rules": [{"id": "chosen", "match": {"name": "project"}, "use": "selected"}]}}
        out = self.root / 'other' / self.out.name
        with patch.object(model_io, "INLINE_LIMIT", 8192), patch.object(
                onnx.external_data_helper, "load_external_data_for_tensor", side_effect=AssertionError("eager read")):
            with self.assertRaisesRegex(ValueError, "aliases"):
                convert_model(cfg, self.src, self.out)
            with self.assertRaisesRegex(ValueError, "UNSUPPORTED_MODEL"):
                convert_model(dict(cfg, model_parameters={"external_data": "inline"}), self.src, out)
            result, metadata = convert_model(cfg, self.src, out)
            self.assertEqual(result, model_io.read_header(out))
            self.assertTrue(model_io.is_large_model(out))
        self.assertTrue(json.loads(Path(metadata['plan']).read_text())['disk_backed'])
        self.assertEqual(metadata['graph_bytes'], out.stat().st_size)
        self.assertEqual(metadata['external_bytes'], Path(metadata['external_data']).stat().st_size)
        self.assertEqual(original.read_bytes(), w.tobytes())
        self.assertFalse(self.out.exists())
        loaded = model_io.read_model(out)
        const = next(n for n in loaded.graph.node if n.op_type == 'Constant')
        np.testing.assert_array_equal(nh.to_array(const.attribute[0].t), w)
        self.assertEqual(sum(n.op_type == "MatMulInteger" for n in loaded.graph.node), 1)
        integer = next(t for t in loaded.graph.initializer if t.data_type == T.INT8)
        np.testing.assert_array_equal(nh.to_array(integer), np.rint(w / (w.max(0) / 127)).astype(np.int8))
