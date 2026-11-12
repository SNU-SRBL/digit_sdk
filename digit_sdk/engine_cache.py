"""DIGIT TensorRT engine preparation and cache resolution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Sequence


def engine_root() -> Path:
    configured = os.environ.get("XDG_CACHE_HOME")
    cache_home = Path(configured) if configured else Path.home() / ".cache"
    if not cache_home.is_absolute():
        cache_home = Path.home() / ".cache"
    return cache_home / "digit_sdk" / "engines" / "depth"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_files(serials: Sequence[str]) -> set[str]:
    shared = f"{serials[0]}/model/depth/dpt_shared_encoder_trt_fp16.engine"
    return {
        shared,
        *(
            f"{serial}/model/depth/{serial}_decoder_trt_fp16.engine"
            for serial in serials
        ),
    }


def _checked_serials(serials: Sequence[str]) -> tuple[str, ...]:
    if isinstance(serials, str):
        raise ValueError("engine resolution requires a sequence of sensor serials")
    serials = tuple(serials)
    if (
        not serials
        or any(
            not isinstance(serial, str)
            or not serial
            or Path(serial).name != serial
            or serial in (".", "..")
            for serial in serials
        )
        or len(set(serials)) != len(serials)
    ):
        raise ValueError("engine resolution requires unique sensor serials")
    return serials


def _read_identity(entry: Path) -> dict:
    try:
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid DIGIT engine manifest: {entry}") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(f"invalid DIGIT engine manifest: {entry}")
    if set(manifest) != {"identity", "files"}:
        raise RuntimeError(f"invalid DIGIT engine manifest: {entry}")
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise RuntimeError(f"invalid DIGIT engine identity: {entry}")
    if (
        identity.get("family") != "depth"
        or identity.get("backend") != "tensorrt"
        or identity.get("precision") != "fp16"
        or identity.get("io_precision") != "fp32"
    ):
        raise RuntimeError(f"unsupported DIGIT engine policy: {entry}")
    if not isinstance(identity.get("source_files"), list):
        raise RuntimeError(f"invalid DIGIT engine source identity: {entry}")
    return identity


def _validate_entry(entry: Path, key: str, serials: Sequence[str]) -> dict:
    identity = _read_identity(entry)
    if identity.get("serials") != list(serials):
        raise RuntimeError(f"DIGIT engine cache identity does not match {serials}")
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, list):
        raise RuntimeError(f"invalid DIGIT engine file list: {entry}")
    recorded = {}
    for item in files:
        if (
            not isinstance(item, dict)
            or set(item) != {"path", "sha256"}
            or not isinstance(item["path"], str)
            or not isinstance(item["sha256"], str)
            or len(item["sha256"]) != 64
        ):
            raise RuntimeError(f"invalid DIGIT engine file record: {entry}")
        relative = PurePosixPath(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"invalid DIGIT engine path: {item['path']!r}")
        if item["path"] in recorded:
            raise RuntimeError(f"duplicate DIGIT engine path: {item['path']!r}")
        path = entry.joinpath(*relative.parts).resolve()
        if entry.resolve() not in path.parents or not path.is_file() or _sha256(path) != item["sha256"]:
            raise RuntimeError(f"DIGIT engine hash mismatch: {path}")
        recorded[item["path"]] = item["sha256"]
    required = _required_files(serials)
    if not required.issubset(recorded):
        raise RuntimeError(
            f"DIGIT engine cache is missing required engines: {sorted(required - recorded.keys())}"
        )
    expected_key = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if expected_key != key:
        raise RuntimeError(f"DIGIT engine cache key does not match manifest: {entry}")
    return identity


def selected_engine_dir(
    serials: Sequence[str], sensors_root: str | Path | None = None
) -> Path:
    """Return the current verified engine entry for the requested sensors."""
    serials = _checked_serials(serials)
    root = engine_root()
    try:
        pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FileNotFoundError(
            f"no prepared DIGIT TensorRT engines in {root}; "
            "call `prepare_depth_engines(sensors_root, serials, base_weights=None)` first"
        ) from exc
    if not isinstance(pointer, dict) or set(pointer) != {"entry"}:
        raise RuntimeError(f"invalid DIGIT engine cache pointer: {root / 'current.json'}")
    key = pointer.get("entry")
    if not isinstance(key, str) or len(key) != 64 or any(
        char not in "0123456789abcdef" for char in key
    ):
        raise RuntimeError(f"invalid DIGIT engine cache pointer: {root / 'current.json'}")
    entry = root / key
    if root.resolve() not in entry.resolve().parents:
        raise RuntimeError(f"DIGIT engine selection escapes cache: {entry}")
    identity = _read_identity(entry)
    prepared_serials = identity.get("serials")
    if (
        not isinstance(prepared_serials, list)
        or tuple(sorted(_checked_serials(prepared_serials))) != tuple(prepared_serials)
        or not set(serials).issubset(prepared_serials)
    ):
        raise RuntimeError(f"DIGIT engine cache does not cover requested serials {serials}")
    _validate_entry(entry, key, prepared_serials)
    if sensors_root is not None:
        root_path = Path(sensors_root).resolve()
        source_files = identity["source_files"]
        if any(
            not isinstance(item, dict)
            or set(item) != {"path", "sha256"}
            or not isinstance(item["path"], str)
            or not isinstance(item["sha256"], str)
            for item in source_files
        ):
            raise RuntimeError(f"invalid DIGIT engine source identity: {entry}")
        expected = {
            item["path"]: item["sha256"]
            for item in source_files
            if any(item["path"].startswith(f"sensors/{serial}/") for serial in serials)
        }
        current = {
            item["path"]: item["sha256"]
            for item in _source_files(root_path, serials)
        }
        if current != expected:
            raise RuntimeError(
                f"DIGIT engine cache is stale for requested sensors {serials}; "
                "prepare engines again"
            )
    if identity.get("model_graph_sha256") != _sha256(
        Path(__file__).with_name("depth.py")
    ) or identity.get("exporter_sha256") != _sha256(
        Path(__file__).with_name("engine_export.py")
    ):
        raise RuntimeError("DIGIT engine cache was prepared by different model code")
    return entry


def shared_engine_path(entry: Path) -> Path:
    identity = _read_identity(entry)
    serials = identity.get("serials")
    if not isinstance(serials, list) or not serials:
        raise RuntimeError(f"invalid DIGIT engine serial list: {entry}")
    return entry / serials[0] / "model" / "depth" / "dpt_shared_encoder_trt_fp16.engine"


def _verify_engines(stage: Path, serials: Sequence[str]) -> None:
    import tensorrt as trt

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    expected = {
        f"{serials[0]}/model/depth/dpt_shared_encoder_trt_fp16.engine": (
            {"image"},
            {"act0", "act1", "act2", "act3"},
        ),
        **{
            f"{serial}/model/depth/{serial}_decoder_trt_fp16.engine": (
                {"act0", "act1", "act2", "act3"},
                {"depth"},
            )
            for serial in serials
        },
    }
    for relative, (inputs, outputs) in expected.items():
        path = stage / relative
        if not path.is_file():
            raise FileNotFoundError(f"exported DIGIT engine missing: {path}")
        engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            raise RuntimeError(f"TensorRT engine failed to deserialize: {path}")
        names = {
            engine.get_tensor_name(index)
            for index in range(engine.num_io_tensors)
        }
        if names != inputs | outputs:
            raise RuntimeError(f"DIGIT engine has unexpected tensor names: {path}")
        if any(
            engine.get_tensor_dtype(name) != trt.float32 for name in names
        ):
            raise RuntimeError(f"DIGIT engine requires FP32 model interfaces: {path}")
        if any(
            engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT
            for name in inputs
        ) or any(
            engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT
            for name in outputs
        ):
            raise RuntimeError(f"DIGIT engine tensor direction is invalid: {path}")


def _source_files(sensors_root: Path, serials: Sequence[str]) -> list[dict]:
    source_files = []
    for serial in serials:
        decoder = sensors_root / serial / "model" / "depth" / "decoder.pth"
        if not decoder.is_file():
            raise FileNotFoundError(f"depth decoder missing for {serial}: {decoder}")
        source_files.append(
            {
                "path": f"sensors/{serial}/model/depth/decoder.pth",
                "sha256": _sha256(decoder),
            }
        )
        config = sensors_root / serial / f"{serial}.yaml"
        if not config.is_file():
            raise FileNotFoundError(f"sensor config missing for {serial}: {config}")
        source_files.append(
            {
                "path": f"sensors/{serial}/{serial}.yaml",
                "sha256": _sha256(config),
            }
        )
    return source_files


def _identity(sensors_root: Path, serials: Sequence[str], base_weights: Path) -> dict:
    source_files = _source_files(sensors_root, serials)
    from . import depth

    from . import engine_export

    exporter = Path(engine_export.__file__)
    depth_code = Path(depth.__file__)
    import tensorrt as trt

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("DIGIT TensorRT engine preparation requires CUDA")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "family": "depth",
        "backend": "tensorrt",
        "precision": "fp16",
        "io_precision": "fp32",
        "serials": list(serials),
        "source_files": source_files,
        "base_weights_sha256": _sha256(base_weights),
        "exporter_sha256": _sha256(exporter),
        "model_graph_sha256": _sha256(depth_code),
        "tensorrt_version": str(trt.__version__),
        "gpu_compute_capability": list(
            torch.cuda.get_device_capability(torch.cuda.current_device())
        ),
        "gpu_name": properties.name,
    }


def prepare_depth_engines(
    sensors_root: str | Path,
    serials: Sequence[str],
    base_weights: str | Path | None = None,
) -> Path:
    """Build and atomically select immutable engines for the source inputs."""
    serials = tuple(sorted(_checked_serials(serials)))
    source_root = Path(sensors_root).resolve()
    if base_weights is None:
        from .depth import _resolve_base

        base_path = _resolve_base()
    else:
        base_path = Path(base_weights).resolve()
        if not base_path.is_file():
            raise FileNotFoundError(f"base weights missing: {base_path}")
    identity = _identity(source_root, serials, base_path)
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    root = engine_root()
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 3 * 1024**3:
        raise RuntimeError(f"less than 3 GiB free for DIGIT engine preparation: {root}")
    entry = root / key
    if root.resolve() not in entry.resolve().parents:
        raise RuntimeError(f"DIGIT engine selection escapes cache: {entry}")
    if entry.exists():
        _validate_entry(entry, key, serials)
    else:
        stage = Path(tempfile.mkdtemp(prefix=".prepare-", dir=root))
        try:
            from . import engine_export

            engine_export.main(
                [
                    "--serials",
                    ",".join(serials),
                    "--sensors-root",
                    str(source_root),
                    "--base-weights",
                    str(base_path),
                    "--output-dir",
                    str(stage),
                ]
            )
            if _identity(source_root, serials, base_path) != identity:
                raise RuntimeError(
                    f"DIGIT source inputs changed during preparation; staging retained at {stage}"
                )
            _verify_engines(stage, serials)
            files = [
                {"path": path.relative_to(stage).as_posix(), "sha256": _sha256(path)}
                for path in sorted(stage.rglob("*"))
                if path.is_file()
            ]
            manifest = {"identity": identity, "files": files}
            (stage / "manifest.json").write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            if entry.exists():
                _validate_entry(entry, key, serials)
            else:
                try:
                    os.replace(stage, entry)
                except OSError:
                    if not entry.exists():
                        raise
                    _validate_entry(entry, key, serials)
            _validate_entry(entry, key, serials)
            if stage.exists():
                shutil.rmtree(stage)
        except Exception as exc:
            if stage.exists():
                raise RuntimeError(
                    f"DIGIT engine preparation failed; staging retained at {stage}: {exc}"
                ) from exc
            raise
    fd, tmp_name = tempfile.mkstemp(prefix=".current-", dir=root)
    pointer_tmp = Path(tmp_name)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"entry": key}, stream, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pointer_tmp, root / "current.json")
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare DIGIT TensorRT depth engines")
    parser.add_argument("--serials", required=True, help="comma-separated sensor serials")
    parser.add_argument("--sensors-root", type=Path, required=True)
    parser.add_argument("--base-weights", type=Path)
    args = parser.parse_args(argv)
    serials = tuple(value.strip() for value in args.serials.split(",") if value.strip())
    if not serials:
        parser.error("--serials requires at least one serial")
    print(prepare_depth_engines(args.sensors_root, serials, args.base_weights))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
