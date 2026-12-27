#!/usr/bin/env python3
"""Validate and benchmark SIEVE attention implementations on real project data.

Examples
--------
Compare vanilla and FlexAttention outputs and gradients using a trained
checkpoint and preprocessed SIEVE data::

    python scripts/attention_performance.py equivalence \
        --experiment-dir outputs/L3_flex \
        --preprocessed-data data/preprocessed.pt \
        --max-batches 8

Benchmark forward and forward/backward time and peak CUDA memory::

    python scripts/attention_performance.py benchmark \
        --experiment-dir outputs/L3_flex \
        --preprocessed-data data/preprocessed.pt \
        --max-batches 8 --warmup 3 --iterations 10 \
        --output outputs/attention_benchmark.json

The commands use ChunkedVariantDataset and collate_chunks, exactly as the
training pipeline does. No synthetic variant tensors are generated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import yaml
from torch.utils.data import DataLoader

# Make ``python scripts/attention_performance.py`` work from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.encoding import (
    AnnotationLevel,
    ChunkedVariantDataset,
    collate_chunks,
    get_feature_dimension,
)
from src.models.sieve import (
    create_sieve_model,
    load_state_dict_with_legacy_upgrade,
    resolve_chromosome_aware,
)


def _canonical_key(key: str) -> str:
    """Remove wrappers introduced by torch.compile and common DDP prefixes."""
    while key.startswith("module."):
        key = key[len("module.") :]
    key = key.replace("._orig_mod.", ".")
    if key.startswith("_orig_mod."):
        key = key[len("_orig_mod.") :]
    return key


def _select_checkpoint(args: argparse.Namespace) -> Tuple[Dict[str, Any], Path]:
    """Load experiment config and select its best checkpoint, or use explicit paths."""
    if args.experiment_dir is not None:
        experiment_dir = Path(args.experiment_dir).expanduser().resolve()
        config_path = experiment_dir / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Experiment config not found: {config_path}")

        with config_path.open() as handle:
            config = yaml.safe_load(handle) or {}

        cv_results_path = experiment_dir / "cv_results.yaml"
        if cv_results_path.is_file():
            with cv_results_path.open() as handle:
                cv_results = yaml.safe_load(handle) or {}
            fold_results = cv_results.get("fold_results", [])
            if not fold_results:
                raise ValueError(
                    f"{cv_results_path} exists but contains no 'fold_results'. "
                    "Pass --checkpoint and --config explicitly."
                )
            best_fold = max(
                range(len(fold_results)),
                key=lambda idx: float(fold_results[idx].get("auc", float("-inf"))),
            )
            checkpoint_path = experiment_dir / f"fold_{best_fold}" / "best_model.pt"
            print(f"Selected fold {best_fold} from {cv_results_path}")
        else:
            checkpoint_path = experiment_dir / "best_model.pt"
    else:
        checkpoint_path = Path(args.checkpoint).expanduser().resolve()
        config_path = Path(args.config).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with config_path.open() as handle:
            config = yaml.safe_load(handle) or {}

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return config, checkpoint_path


def _extract_model_state(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Extract the SIEVE state dict from either a base or chunked checkpoint."""
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint does not contain a non-empty model_state_dict/state_dict")

    # Training normally saves ChunkedSIEVEModel, whose base SIEVE keys start
    # with ``base_model.``. Explainability checkpoints can also contain a base
    # SIEVE state dict without this prefix.
    base_keys = {
        key[len("base_model.") :]: value
        for key, value in state.items()
        if key.startswith("base_model.")
    }
    if base_keys:
        return base_keys
    return dict(state)


def _load_weights_by_canonical_name(
    model: torch.nn.Module,
    source_state: Dict[str, torch.Tensor],
) -> None:
    """Load weights while accounting for optional torch.compile _orig_mod wrappers."""
    source_by_name: Dict[str, torch.Tensor] = {}
    for key, value in source_state.items():
        source_by_name[_canonical_key(key)] = value

    target_state = model.state_dict()
    mapped: Dict[str, torch.Tensor] = {}
    missing_required: List[str] = []
    for target_key in target_state:
        canonical = _canonical_key(target_key)
        if canonical in source_by_name:
            mapped[target_key] = source_by_name[canonical]
        elif canonical.startswith("variant_encoder.") or canonical.startswith("attention."):
            missing_required.append(target_key)

    # Older checkpoints can legitimately lack newly introduced chromosome
    # embeddings or use an older positional-bias table. The project's loader
    # handles those compatibility cases. Missing encoder/attention weights,
    # however, would make the comparison meaningless.
    if missing_required:
        preview = ", ".join(missing_required[:8])
        raise ValueError(
            "Checkpoint is missing required encoder/attention parameters after "
            f"normalising compiled names: {preview}"
        )
    load_state_dict_with_legacy_upgrade(model, mapped)


def _load_samples_and_dataset(args: argparse.Namespace, config: Dict[str, Any]):
    """Build the same real-data chunk dataset used by SIEVE training."""
    data_path = Path(args.preprocessed_data).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Preprocessed data not found: {data_path}")

    print(f"Loading preprocessed samples from {data_path}")
    preprocessed = torch.load(data_path, map_location="cpu", weights_only=False)
    if not isinstance(preprocessed, dict) or "samples" not in preprocessed:
        raise ValueError("Preprocessed file must contain a 'samples' entry")
    samples = preprocessed["samples"]
    if not samples:
        raise ValueError("Preprocessed data contains no samples")
    print(f"Loaded {len(samples):,} samples")

    level_name = config.get("level") or config.get("annotation_level")
    if not level_name:
        raise ValueError("The experiment config must contain 'level' (for example L2 or L3)")
    try:
        annotation_level = AnnotationLevel[level_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported annotation level in config: {level_name!r}") from exc

    chunk_size = args.chunk_size or int(config.get("chunk_size", 3000))
    chunk_overlap = (
        args.chunk_overlap
        if args.chunk_overlap is not None
        else int(config.get("chunk_overlap", 0))
    )
    if chunk_size <= 0:
        raise ValueError("--chunk-size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("--chunk-overlap must be >= 0 and smaller than --chunk-size")

    dataset = ChunkedVariantDataset(
        samples=samples,
        annotation_level=annotation_level,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_chunks,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda") and args.num_workers > 0,
    )
    print(
        f"Prepared {len(dataset):,} real variant chunks "
        f"(chunk_size={chunk_size:,}, overlap={chunk_overlap:,}, "
        f"genes={dataset.num_genes:,}, chromosomes={dataset.num_chromosomes})"
    )
    return dataset, loader, annotation_level


def _build_models(
    config: Dict[str, Any],
    dataset: ChunkedVariantDataset,
    annotation_level: AnnotationLevel,
    checkpoint_state: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    dropout: float,
):
    """Build vanilla and Flex SIEVE models and load identical checkpoint weights."""
    model_config = dict(config)
    model_config["input_dim"] = int(
        model_config.get("input_dim") or get_feature_dimension(annotation_level)
    )
    model_config["num_chromosomes"] = dataset.num_chromosomes
    model_config["chromosome_aware"] = resolve_chromosome_aware(config, checkpoint_state)
    model_config.setdefault("num_position_buckets", 32)
    model_config.setdefault("max_distance", 100000)
    model_config["dropout"] = float(dropout)

    models = {}
    for attention_layer in ("vanilla", "flex"):
        current_config = dict(model_config)
        current_config["attention_layer"] = attention_layer
        model = create_sieve_model(current_config, num_genes=dataset.num_genes)
        _load_weights_by_canonical_name(model, checkpoint_state)
        model = model.to(device)
        model.eval()
        models[attention_layer] = model

    print(
        "Loaded the same checkpoint weights into vanilla and FlexAttention "
        f"models (chromosome_aware={model_config['chromosome_aware']}, "
        f"latent_dim={model_config.get('latent_dim', 64)}, "
        f"heads={model_config.get('num_heads', 4)}, "
        f"layers={model_config.get('num_attention_layers', 2)})"
    )
    return models


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved = {}
    for key in ("features", "positions", "mask", "chrom_ids"):
        if key in batch:
            moved[key] = batch[key].to(device, non_blocking=device.type == "cuda")
    if "chrom_ids" not in moved:
        moved["chrom_ids"] = None
    return moved


def _iter_batches(loader: Iterable, max_batches: int):
    for index, batch in enumerate(loader):
        if max_batches > 0 and index >= max_batches:
            break
        yield index, batch


def _encode_batch(model: torch.nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return model.variant_encoder(batch["features"])


def _masked_loss(output: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.unsqueeze(-1).to(dtype=output.dtype)
    denominator = (valid.sum() * output.shape[-1]).clamp_min(1.0)
    return (output.square() * valid).sum() / denominator


def _error_stats(reference: torch.Tensor, candidate: torch.Tensor) -> Dict[str, float]:
    diff = (reference.detach() - candidate.detach()).abs()
    scale = torch.maximum(reference.detach().abs(), candidate.detach().abs()).clamp_min(1e-12)
    return {
        "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
        "max_rel": float((diff / scale).max().item()) if diff.numel() else 0.0,
    }


def _canonical_parameters(module: torch.nn.Module) -> Dict[str, torch.nn.Parameter]:
    return {_canonical_key(name): parameter for name, parameter in module.named_parameters()}


def run_equivalence(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "FlexAttention equivalence requires a CUDA device in this project. "
            "Run with --device cuda on a machine with a supported NVIDIA GPU."
        )

    config, checkpoint_path = _select_checkpoint(args)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = _extract_model_state(checkpoint)
    dataset, loader, annotation_level = _load_samples_and_dataset(args, config)
    device = torch.device(args.device)
    models = _build_models(
        config, dataset, annotation_level, source_state, device, dropout=0.0
    )
    vanilla_attention = models["vanilla"].attention
    flex_attention = models["flex"].attention
    vanilla_params = _canonical_parameters(vanilla_attention)
    flex_params = _canonical_parameters(flex_attention)

    if vanilla_params.keys() != flex_params.keys():
        raise RuntimeError("Vanilla and FlexAttention parameter names do not match")
    parameter_names = sorted(vanilla_params)

    batch_results = []
    totals = {
        "output": {"max_abs": 0.0, "max_rel": 0.0},
        "input_gradient": {"max_abs": 0.0, "max_rel": 0.0},
        "parameter_gradient": {"max_abs": 0.0, "max_rel": 0.0},
    }
    passed = True

    for batch_index, raw_batch in _iter_batches(loader, args.max_batches):
        batch = _move_batch(raw_batch, device)
        if batch["features"].shape[1] == 0 or not bool(batch["mask"].any()):
            print(f"Skipping batch {batch_index}: it contains no valid variants")
            continue

        embeddings = _encode_batch(models["vanilla"], batch)
        x_vanilla = embeddings.detach().clone().requires_grad_(True)
        x_flex = embeddings.detach().clone().requires_grad_(True)

        out_vanilla, _ = vanilla_attention(
            x_vanilla, batch["positions"], batch["mask"],
            chrom_ids=batch["chrom_ids"],
        )
        out_flex, _ = flex_attention(
            x_flex, batch["positions"], batch["mask"],
            chrom_ids=batch["chrom_ids"],
        )

        output_error = _error_stats(out_vanilla, out_flex)
        output_ok = torch.allclose(
            out_vanilla, out_flex, rtol=args.rtol, atol=args.atol
        )

        loss_vanilla = _masked_loss(out_vanilla, batch["mask"])
        loss_flex = _masked_loss(out_flex, batch["mask"])
        vanilla_targets = [x_vanilla] + [vanilla_params[name] for name in parameter_names]
        flex_targets = [x_flex] + [flex_params[name] for name in parameter_names]
        gradients_vanilla = torch.autograd.grad(
            loss_vanilla, vanilla_targets, allow_unused=True
        )
        gradients_flex = torch.autograd.grad(
            loss_flex, flex_targets, allow_unused=True
        )

        input_grad_ok = True
        if (gradients_vanilla[0] is None) != (gradients_flex[0] is None):
            input_grad_ok = False
            input_grad_error = {"max_abs": math.inf, "max_rel": math.inf}
        elif gradients_vanilla[0] is None:
            input_grad_error = {"max_abs": 0.0, "max_rel": 0.0}
        else:
            input_grad_error = _error_stats(gradients_vanilla[0], gradients_flex[0])
            input_grad_ok = torch.allclose(
                gradients_vanilla[0], gradients_flex[0], rtol=args.grad_rtol, atol=args.grad_atol
            )

        parameter_grad_error = {"max_abs": 0.0, "max_rel": 0.0}
        parameter_grad_ok = True
        for name, grad_vanilla, grad_flex in zip(
            parameter_names, gradients_vanilla[1:], gradients_flex[1:]
        ):
            if (grad_vanilla is None) != (grad_flex is None):
                parameter_grad_ok = False
                parameter_grad_error = {"max_abs": math.inf, "max_rel": math.inf}
                break
            if grad_vanilla is None:
                continue
            error = _error_stats(grad_vanilla, grad_flex)
            parameter_grad_error["max_abs"] = max(
                parameter_grad_error["max_abs"], error["max_abs"]
            )
            parameter_grad_error["max_rel"] = max(
                parameter_grad_error["max_rel"], error["max_rel"]
            )
            if not torch.allclose(
                grad_vanilla, grad_flex, rtol=args.grad_rtol, atol=args.grad_atol
            ):
                parameter_grad_ok = False

        batch_passed = output_ok and input_grad_ok and parameter_grad_ok
        passed = passed and batch_passed
        for key, error in (
            ("output", output_error),
            ("input_gradient", input_grad_error),
            ("parameter_gradient", parameter_grad_error),
        ):
            totals[key]["max_abs"] = max(totals[key]["max_abs"], error["max_abs"])
            totals[key]["max_rel"] = max(totals[key]["max_rel"], error["max_rel"])

        result = {
            "batch": batch_index,
            "sample_ids": raw_batch.get("sample_ids", []),
            "batch_shape": list(batch["features"].shape[:2]),
            "valid_variants": int(batch["mask"].sum().item()),
            "output": output_error,
            "input_gradient": input_grad_error,
            "parameter_gradient": parameter_grad_error,
            "passed": bool(batch_passed),
        }
        batch_results.append(result)
        print(
            f"Batch {batch_index}: valid_variants={result['valid_variants']:,}, "
            f"output_max_abs={output_error['max_abs']:.3e}, "
            f"input_grad_max_abs={input_grad_error['max_abs']:.3e}, "
            f"parameter_grad_max_abs={parameter_grad_error['max_abs']:.3e}, "
            f"passed={batch_passed}"
        )

        del out_vanilla, out_flex, gradients_vanilla, gradients_flex
        del x_vanilla, x_flex, embeddings, loss_vanilla, loss_flex
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if not batch_results:
        raise RuntimeError("No non-empty data batches were available for the equivalence test")

    report = {
        "command": "equivalence",
        "passed": bool(passed),
        "checkpoint": str(checkpoint_path),
        "preprocessed_data": str(Path(args.preprocessed_data).resolve()),
        "annotation_level": annotation_level.name,
        "batches_checked": len(batch_results),
        "rtol": args.rtol,
        "atol": args.atol,
        "grad_rtol": args.grad_rtol,
        "grad_atol": args.grad_atol,
        "max_errors": totals,
        "batch_results": batch_results,
    }
    _write_report(report, args.output)
    print(
        "\nEquivalence result: "
        + ("PASS" if passed else "FAIL")
        + f" ({len(batch_results)} real-data batches checked)"
    )
    return report


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_one_mode(
    module: torch.nn.Module,
    embeddings: torch.Tensor,
    positions: torch.Tensor,
    mask: torch.Tensor,
    chrom_ids: Optional[torch.Tensor],
    *,
    device: torch.device,
    mode: str,
    warmup: int,
    iterations: int,
) -> Dict[str, float]:
    """Measure steady-state call latency and peak additional CUDA allocation."""
    is_training = mode == "forward_backward"
    module.train(is_training)

    def run_once() -> None:
        if is_training:
            module.zero_grad(set_to_none=True)
            x = embeddings.detach().requires_grad_(True)
            output, _ = module(x, positions, mask, chrom_ids=chrom_ids)
            _masked_loss(output, mask).backward()
            module.zero_grad(set_to_none=True)
            del output, x
        else:
            with torch.no_grad():
                output, _ = module(embeddings, positions, mask, chrom_ids=chrom_ids)
            del output

    warmup_times = []
    for _ in range(warmup):
        _sync(device)
        start = time.perf_counter()
        run_once()
        _sync(device)
        warmup_times.append(time.perf_counter() - start)

    gc.collect()
    torch.cuda.empty_cache()
    _sync(device)
    baseline_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    iteration_times = []
    for _ in range(iterations):
        _sync(device)
        start = time.perf_counter()
        run_once()
        _sync(device)
        iteration_times.append(time.perf_counter() - start)

    peak_bytes = torch.cuda.max_memory_allocated(device)
    module.eval()
    return {
        "first_warmup_seconds": float(warmup_times[0]) if warmup_times else 0.0,
        "warmup_total_seconds": float(sum(warmup_times)),
        "latency_median_ms": float(statistics.median(iteration_times) * 1000.0),
        "latency_mean_ms": float(statistics.mean(iteration_times) * 1000.0),
        "latency_min_ms": float(min(iteration_times) * 1000.0),
        "latency_max_ms": float(max(iteration_times) * 1000.0),
        "peak_allocated_mb": float(peak_bytes / (1024**2)),
        "peak_additional_mb": float(max(0, peak_bytes - baseline_bytes) / (1024**2)),
        "baseline_allocated_mb": float(baseline_bytes / (1024**2)),
    }


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "The FlexAttention time/memory benchmark requires CUDA. "
            "Run with --device cuda on a machine with a supported NVIDIA GPU."
        )
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.warmup < 1:
        raise ValueError("--warmup must be at least 1")

    config, checkpoint_path = _select_checkpoint(args)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = _extract_model_state(checkpoint)
    dataset, loader, annotation_level = _load_samples_and_dataset(args, config)
    device = torch.device(args.device)
    models = _build_models(
        config,
        dataset,
        annotation_level,
        source_state,
        device,
        dropout=float(config.get("dropout", 0.1)),
    )

    results_by_model = {"vanilla": [], "flex": []}
    for batch_index, raw_batch in _iter_batches(loader, args.max_batches):
        batch = _move_batch(raw_batch, device)
        if batch["features"].shape[1] == 0 or not bool(batch["mask"].any()):
            print(f"Skipping batch {batch_index}: it contains no valid variants")
            continue

        embeddings = _encode_batch(models["vanilla"], batch)
        batch_record = {
            "batch": batch_index,
            "sample_ids": raw_batch.get("sample_ids", []),
            "batch_size": int(batch["features"].shape[0]),
            "padded_variants_per_chunk": int(batch["features"].shape[1]),
            "valid_variants": int(batch["mask"].sum().item()),
        }

        for name in ("vanilla", "flex"):
            module = models[name].attention
            forward = _measure_one_mode(
                module,
                embeddings,
                batch["positions"],
                batch["mask"],
                batch["chrom_ids"],
                device=device,
                mode="forward",
                warmup=args.warmup,
                iterations=args.iterations,
            )
            backward = _measure_one_mode(
                module,
                embeddings,
                batch["positions"],
                batch["mask"],
                batch["chrom_ids"],
                device=device,
                mode="forward_backward",
                warmup=args.warmup,
                iterations=args.iterations,
            )
            batch_record[name] = {"forward": forward, "forward_backward": backward}
            print(
                f"Batch {batch_index} | {name:7s} | "
                f"forward={forward['latency_median_ms']:.3f} ms, "
                f"fwd+bwd={backward['latency_median_ms']:.3f} ms, "
                f"forward_peak={forward['peak_allocated_mb']:.1f} MB, "
                f"train_peak={backward['peak_allocated_mb']:.1f} MB"
            )
            results_by_model[name].append({
                "batch": batch_index,
                "sample_ids": raw_batch.get("sample_ids", []),
                "metrics": batch_record[name],
            })

        del embeddings
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if not results_by_model["vanilla"] or not results_by_model["flex"]:
        raise RuntimeError("No non-empty real-data batches were available for benchmarking")

    summary = {}
    for name, records in results_by_model.items():
        summary[name] = {}
        for mode in ("forward", "forward_backward"):
            summary[name][mode] = {
                "median_batch_latency_ms": float(
                    statistics.median(
                        record["metrics"][mode]["latency_median_ms"] for record in records
                    )
                ),
                "mean_batch_latency_ms": float(
                    statistics.mean(
                        record["metrics"][mode]["latency_mean_ms"] for record in records
                    )
                ),
                "max_peak_allocated_mb": float(
                    max(record["metrics"][mode]["peak_allocated_mb"] for record in records)
                ),
                "max_peak_additional_mb": float(
                    max(record["metrics"][mode]["peak_additional_mb"] for record in records)
                ),
                "first_batch_first_warmup_seconds": float(
                    records[0]["metrics"][mode]["first_warmup_seconds"]
                ),
            }

    report = {
        "command": "benchmark",
        "checkpoint": str(checkpoint_path),
        "preprocessed_data": str(Path(args.preprocessed_data).resolve()),
        "annotation_level": annotation_level.name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "batches_measured": len(results_by_model["vanilla"]),
        "warmup_iterations": args.warmup,
        "timed_iterations_per_batch": args.iterations,
        "summary": summary,
        "batch_results": [
            {
                "batch": results_by_model["vanilla"][idx]["batch"],
                "sample_ids": results_by_model["vanilla"][idx]["sample_ids"],
                "vanilla": results_by_model["vanilla"][idx]["metrics"],
                "flex": results_by_model["flex"][idx]["metrics"],
            }
            for idx in range(len(results_by_model["vanilla"]))
        ],
    }
    _write_report(report, args.output)

    print("\nAggregate benchmark (median latency across data batches)")
    print(f"{'Implementation':<16}{'Mode':<20}{'Latency (ms)':>14}{'Peak memory (MB)':>20}")
    for name in ("vanilla", "flex"):
        for mode, label in (("forward", "Forward"), ("forward_backward", "Forward + backward")):
            values = summary[name][mode]
            print(
                f"{name:<16}{label:<20}{values['median_batch_latency_ms']:>14.3f}"
                f"{values['max_peak_allocated_mb']:>20.1f}"
            )
    return report


def _write_report(report: Dict[str, Any], output_path: Optional[str]) -> None:
    if not output_path:
        return
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(report, handle, indent=2)
    print(f"Report saved to {path}")


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--experiment-dir",
        help="Experiment directory containing config.yaml and checkpoint(s)",
    )
    model_group.add_argument("--checkpoint", help="Path to a model checkpoint (.pt)")
    parser.add_argument(
        "--config",
        help="Path to config.yaml (required with --checkpoint)",
    )
    parser.add_argument(
        "--preprocessed-data", required=True,
        help="Preprocessed SIEVE data (.pt file containing 'samples')",
    )
    parser.add_argument("--device", default="cuda", help="CUDA device (default: cuda)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of real variant chunks per batch")
    parser.add_argument("--chunk-size", type=int, default=None,
                        help="Variants per chunk (default: use saved training config)")
    parser.add_argument("--chunk-overlap", type=int, default=None,
                        help="Chunk overlap (default: use saved training config)")
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Maximum real-data batches to process; 0 means all batches")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers (default: 0)")
    parser.add_argument("--output", default=None,
                        help="Optional path for a JSON report")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check SIEVE vanilla/FlexAttention equivalence and "
            "benchmark real-data performance"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    equivalence = subparsers.add_parser(
        "equivalence", help="Compare forward outputs and gradients on real data"
    )
    _add_common_arguments(equivalence)
    equivalence.add_argument("--rtol", type=float, default=1e-4,
                             help="Relative tolerance for forward-output comparison")
    equivalence.add_argument("--atol", type=float, default=1e-5,
                             help="Absolute tolerance for forward-output comparison")
    equivalence.add_argument("--grad-rtol", type=float, default=1e-4,
                             help="Relative tolerance for gradient comparison")
    equivalence.add_argument("--grad-atol", type=float, default=1e-5,
                             help="Absolute tolerance for gradient comparison")

    benchmark = subparsers.add_parser(
        "benchmark", help="Measure forward/backward time and CUDA memory on real data"
    )
    _add_common_arguments(benchmark)
    benchmark.add_argument("--warmup", type=int, default=3,
                            help="Warm-up calls per data batch and mode")
    benchmark.add_argument("--iterations", type=int, default=10,
                            help="Timed calls per data batch and mode")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.checkpoint and not args.config:
        parser.error("--config is required when --checkpoint is supplied")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_batches < 0:
        parser.error("--max-batches must be >= 0")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    if args.command == "equivalence":
        report = run_equivalence(args)
        if not report["passed"]:
            raise SystemExit(1)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
