"""Focused exporter policy tests; no model export or TensorRT build."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/export_trt_fp16.py"
_SPEC = importlib.util.spec_from_file_location("digit_export_trt_fp16", _SCRIPT)
exporter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(exporter)


def test_trt10_fp16_builder_api_is_supported():
    trt10 = SimpleNamespace(BuilderFlag=SimpleNamespace(FP16=1))
    exporter._require_fp16_builder_flag(trt10)


def test_unsupported_fp16_builder_api_fails_without_conversion_output(tmp_path):
    converted = tmp_path / "model_fp16.onnx"
    with pytest.raises(RuntimeError, match="strongly typed low-precision conversion is unsupported"):
        exporter._require_fp16_builder_flag(SimpleNamespace(BuilderFlag=SimpleNamespace()))
    assert not converted.exists()


def test_onnx_validation_does_not_invoke_optional_ort(monkeypatch, tmp_path):
    calls = []
    onnx = SimpleNamespace(checker=SimpleNamespace(check_model=lambda path: calls.append(path)))
    monkeypatch.setitem(sys.modules, "onnx", onnx)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    graph = tmp_path / "model.onnx"

    exporter._verify_onnx(graph, None, [], [], [])

    assert calls == [str(graph)]
