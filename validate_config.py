#!/usr/bin/env python3
import argparse
import sys
from suite_config import validate_optional_suites

try:
    import yaml
except ModuleNotFoundError:
    print("[CONFIG][ERROR] Missing dependency: PyYAML. Run env_setup.sh or activate the project venv.", file=sys.stderr)
    sys.exit(1)


def is_pos_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_nonneg_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_nonneg_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and value == value and value not in (float("inf"),) and value >= 0)


def check_seconds(label, data, keys, errors, positive=False):
    for key in keys:
        if key in data and data[key] is not None:
            value = data[key]
            if not is_nonneg_number(value) or value > 7200 or (positive and value <= 0):
                bound = "positive" if positive else "non-negative"
                errors.append(f"{label}.{key} must be a {bound} number of seconds up to 7200")


def expect_keys(section_name, data, allowed, errors):
    unknown = sorted(set(data) - set(allowed))
    for key in unknown:
        errors.append(f"{section_name}: unsupported key '{key}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise SystemExit('[CONFIG][ERROR] root must be a mapping')
    errors = validate_optional_suites(cfg)
    expect_keys(
        "root",
        cfg,
        {"gpu_backend", "gpu_include", "repeat", "results_dir", "preflight", "llm_train", "llm_train_real", "llm_infer", "llm_infer_matrix", "sd_infer", "blender", "vision_infer", "kernel_bench", "llm_serve", "pearlhash", "smoke_mode", "benchmark_profile", "measurement"},
        errors,
    )
    if cfg.get("gpu_backend", "auto") not in {"auto", "nvidia", "amd"}:
        errors.append("gpu_backend must be one of auto, nvidia, amd")

    if cfg.get("benchmark_profile", "general") not in {"general", "single_gpu_baseline"}:
        errors.append("benchmark_profile must be general or single_gpu_baseline")

    if not is_pos_int(cfg.get("repeat", 1)):
        errors.append("repeat must be a positive integer")
    if not isinstance(cfg.get("results_dir", "results"), str) or not cfg.get("results_dir", "results").strip():
        errors.append("results_dir must be a non-empty string")
    gpu_include = cfg.get("gpu_include", [])
    if not isinstance(gpu_include, list) or not all(is_nonneg_int(v) for v in gpu_include):
        errors.append("gpu_include must be a list of non-negative integers")
    elif len(set(gpu_include)) != len(gpu_include):
        errors.append("gpu_include must not contain duplicates")
    if "smoke_mode" in cfg and not isinstance(cfg["smoke_mode"], bool):
        errors.append("smoke_mode must be true or false")

    measurement = cfg.get("measurement", {})
    if measurement is not None:
        if not isinstance(measurement, dict):
            errors.append("measurement must be a mapping if provided")
        else:
            expect_keys("measurement", measurement, {"warmup_s", "duration_s", "power_interval_s"}, errors)
            for key in ("warmup_s", "duration_s"):
                if key in measurement and not (is_nonneg_int(measurement[key]) and measurement[key] <= 7200):
                    errors.append(f"measurement.{key} must be an integer number of seconds up to 7200")
            if measurement.get("duration_s") == 0:
                errors.append("measurement.duration_s must be positive")
            check_seconds("measurement", measurement, ("power_interval_s",), errors, positive=True)

    preflight = cfg.get("preflight", {})
    if preflight is not None:
        if not isinstance(preflight, dict):
            errors.append("preflight must be a mapping if provided")
        else:
            expect_keys("preflight", preflight, {"machine_state_strict", "blender_strict"}, errors)
            if "machine_state_strict" in preflight and not isinstance(preflight["machine_state_strict"], bool):
                errors.append("preflight.machine_state_strict must be true or false")
            if "blender_strict" in preflight and not isinstance(preflight["blender_strict"], bool):
                errors.append("preflight.blender_strict must be true or false")

    llm_train = cfg.get("llm_train")
    if not isinstance(llm_train, dict):
        errors.append("llm_train section is required")
    else:
        expect_keys(
            "llm_train",
            llm_train,
            {"enabled", "dtype", "world_sizes", "include_all_gpus", "hidden_size", "n_layers", "n_heads", "seq_len", "batch_size", "steps", "pair_selection",
             "warmup_steps", "warmup_s", "duration_s", "min_steps"},
            errors,
        )
        check_seconds("llm_train", llm_train, ("warmup_s",), errors)
        check_seconds("llm_train", llm_train, ("duration_s",), errors, positive=True)
        for key in ("warmup_steps", "min_steps"):
            if key in llm_train and not is_pos_int(llm_train[key]):
                errors.append(f"llm_train.{key} must be a positive integer")
        if llm_train.get("dtype") not in {"bf16", "fp16", "fp32"}:
            errors.append("llm_train.dtype must be one of bf16, fp16, fp32")
        world_sizes = llm_train.get("world_sizes", [1])
        if not isinstance(world_sizes, list) or not world_sizes or not all(is_pos_int(v) for v in world_sizes):
            errors.append("llm_train.world_sizes must be a non-empty list of positive integers")
        if not isinstance(llm_train.get("include_all_gpus", False), bool):
            errors.append("llm_train.include_all_gpus must be true or false")
        for key in ("hidden_size", "n_layers", "n_heads", "seq_len", "batch_size", "steps"):
            if not is_pos_int(llm_train.get(key)):
                errors.append(f"llm_train.{key} must be a positive integer")
        pair_selection = llm_train.get("pair_selection", {})
        if pair_selection is not None:
            if not isinstance(pair_selection, dict):
                errors.append("llm_train.pair_selection must be a mapping if provided")
            else:
                expect_keys(
                    "llm_train.pair_selection",
                    pair_selection,
                    {"enabled", "strategy", "probe_steps", "candidate_limit"},
                    errors,
                )
                if "enabled" in pair_selection and not isinstance(pair_selection["enabled"], bool):
                    errors.append("llm_train.pair_selection.enabled must be true or false")
                if pair_selection.get("strategy", "benchmark") not in {"benchmark", "topology", "first"}:
                    errors.append("llm_train.pair_selection.strategy must be one of benchmark, topology, first")
                if "probe_steps" in pair_selection and not is_pos_int(pair_selection["probe_steps"]):
                    errors.append("llm_train.pair_selection.probe_steps must be a positive integer")
                if "candidate_limit" in pair_selection and not is_nonneg_int(pair_selection["candidate_limit"]):
                    errors.append("llm_train.pair_selection.candidate_limit must be a non-negative integer")

        if is_pos_int(llm_train.get("hidden_size")) and is_pos_int(llm_train.get("n_heads")):
            if llm_train["hidden_size"] % llm_train["n_heads"] != 0:
                errors.append("llm_train.hidden_size must be divisible by llm_train.n_heads")

    llm_train_real = cfg.get("llm_train_real", {})
    if llm_train_real is not None:
        if not isinstance(llm_train_real, dict):
            errors.append("llm_train_real must be a mapping if provided")
        else:
            expect_keys(
                "llm_train_real",
                llm_train_real,
                {"enabled", "model", "revision", "dtype", "seq_len", "batch_size", "steps", "warmup_steps"},
                errors,
            )
            if "enabled" in llm_train_real and not isinstance(llm_train_real["enabled"], bool):
                errors.append("llm_train_real.enabled must be true or false")
            if llm_train_real.get("enabled", False):
                if not isinstance(llm_train_real.get("model"), str) or not llm_train_real["model"].strip():
                    errors.append("llm_train_real.model must be a non-empty string when enabled")
                if llm_train_real.get("dtype") not in {"bf16", "fp16", "fp32"}:
                    errors.append("llm_train_real.dtype must be one of bf16, fp16, fp32")
                for key in ("seq_len", "batch_size", "steps"):
                    if not is_pos_int(llm_train_real.get(key)):
                        errors.append(f"llm_train_real.{key} must be a positive integer when enabled")
                if is_pos_int(llm_train_real.get('seq_len')) and llm_train_real['seq_len'] < 2:
                    errors.append('llm_train_real.seq_len must be at least 2')
                if not is_nonneg_int(llm_train_real.get('warmup_steps', 2)):
                    errors.append('llm_train_real.warmup_steps must be a non-negative integer')

    llm_infer = cfg.get("llm_infer")
    if not isinstance(llm_infer, dict):
        errors.append("llm_infer section is required")
    else:
        expect_keys(
            "llm_infer",
            llm_infer,
            {"enabled", "backend", "model", "revision", "dtype", "prompt_len", "output_len", "batch_sizes", "tensor_parallel_sizes", "multi_gpu_mode",
             "vllm_version", "max_model_len", "enable_prefix_caching", "sample_vram", "expected_quantization"},
            errors,
        )
        if llm_infer.get("backend", "transformers") not in {"transformers", "vllm"}:
            errors.append("llm_infer.backend must be one of transformers, vllm")
        if llm_infer.get("multi_gpu_mode", "single") not in {"single", "replicated"}:
            errors.append("llm_infer.multi_gpu_mode must be 'single' or 'replicated'")
        if not isinstance(llm_infer.get("model"), str) or not llm_infer["model"].strip():
            errors.append("llm_infer.model must be a non-empty string")
        if llm_infer.get("dtype") not in {"float16", "half", "bfloat16", "float32", "float", "auto"}:
            errors.append("llm_infer.dtype must be one of auto, float16, half, bfloat16, float32, float")
        for key in ("prompt_len", "output_len"):
            if not is_pos_int(llm_infer.get(key)):
                errors.append(f"llm_infer.{key} must be a positive integer")
        if "vllm_version" in llm_infer and (
            not isinstance(llm_infer["vllm_version"], str) or not llm_infer["vllm_version"].strip()
        ):
            errors.append("llm_infer.vllm_version must be a non-empty string")
        if "max_model_len" in llm_infer:
            lengths = [llm_infer.get(key) for key in ("prompt_len", "output_len")]
            limit = llm_infer["max_model_len"]
            if not is_pos_int(limit) or (all(map(is_pos_int, lengths)) and limit < sum(lengths)):
                errors.append("llm_infer.max_model_len must cover the prompt and output token lengths")
        for key in ("enable_prefix_caching", "sample_vram"):
            if key in llm_infer and not isinstance(llm_infer[key], bool):
                errors.append(f"llm_infer.{key} must be true or false")
        for key in ("batch_sizes", "tensor_parallel_sizes"):
            values = llm_infer.get(key)
            if not isinstance(values, list) or not values or not all(is_pos_int(v) for v in values):
                errors.append(f"llm_infer.{key} must be a non-empty list of positive integers")

    matrix = cfg.get("llm_infer_matrix", [])
    if not isinstance(matrix, list):
        errors.append("llm_infer_matrix must be a list")
    else:
        seen = set()
        for index, entry in enumerate(matrix):
            label = f"llm_infer_matrix[{index}]"
            if not isinstance(entry, dict):
                errors.append(f"{label} must be a mapping")
                continue
            expect_keys(label, entry, {"model", "revision", "image_sizes", "tensor_parallel_sizes",
                                       "batch_sizes", "prompt_lens", "output_len", "quantization"}, errors)
            if "quantization" in entry:
                if "tensor_parallel_sizes" not in entry:
                    errors.append(f"{label}.quantization applies only to vLLM (tensor_parallel_sizes) entries")
                if entry["quantization"] not in ("fp8",):
                    errors.append(f"{label}.quantization must be fp8")
            if "output_len" in entry and not is_pos_int(entry["output_len"]):
                errors.append(f"{label}.output_len must be a positive integer")
            model = entry.get("model")
            if not isinstance(model, str) or not model.strip() or model in seen:
                errors.append(f"{label}.model must be a unique non-empty model ID")
            else:
                seen.add(model)
            if not isinstance(entry.get("revision", "main"), str) or not entry.get("revision", "main").strip():
                errors.append(f"{label}.revision must be a non-empty string")
            if "image_sizes" in entry and "tensor_parallel_sizes" in entry:
                errors.append(f"{label} cannot combine image_sizes and tensor_parallel_sizes")
            for key in ("image_sizes", "tensor_parallel_sizes", "batch_sizes", "prompt_lens"):
                if key in entry:
                    values = entry[key]
                    if not isinstance(values, list) or not values or any(not is_pos_int(v) for v in values):
                        errors.append(f"{label}.{key} must contain positive integers")
                    elif len(set(values)) != len(values):
                        errors.append(f"{label}.{key} must not contain duplicates")

    sd_infer = cfg.get("sd_infer")
    if not isinstance(sd_infer, dict):
        errors.append("sd_infer section is required")
    else:
        expect_keys(
            "sd_infer",
            sd_infer,
            {"enabled", "model", "revision", "steps", "sizes", "per_gpu_batch", "multi_gpu_mode", "emit_worker_rows",
             "iterations", "warmup_s", "min_duration_s"},
            errors,
        )
        if "iterations" in sd_infer and not is_pos_int(sd_infer["iterations"]):
            errors.append("sd_infer.iterations must be a positive integer")
        check_seconds("sd_infer", sd_infer, ("warmup_s", "min_duration_s"), errors)
        if not isinstance(sd_infer.get("model"), str) or not sd_infer["model"].strip():
            errors.append("sd_infer.model must be a non-empty string")
        if not is_pos_int(sd_infer.get("steps")):
            errors.append("sd_infer.steps must be a positive integer")
        sizes = sd_infer.get("sizes")
        if not isinstance(sizes, list) or not sizes or not all(is_pos_int(v) for v in sizes):
            errors.append("sd_infer.sizes must be a non-empty list of positive integers")
        if not is_pos_int(sd_infer.get("per_gpu_batch")):
            errors.append("sd_infer.per_gpu_batch must be a positive integer")
        if sd_infer.get("multi_gpu_mode", "single") not in {"single", "replicated"}:
            errors.append("sd_infer.multi_gpu_mode must be 'single' or 'replicated'")
        if "emit_worker_rows" in sd_infer and not isinstance(sd_infer["emit_worker_rows"], bool):
            errors.append("sd_infer.emit_worker_rows must be true or false")

    for section in ("llm_train", "llm_infer", "sd_infer", "llm_train_real"):
        values = cfg.get(section)
        if isinstance(values, dict) and 'enabled' in values and not isinstance(values['enabled'], bool):
            errors.append(f'{section}.enabled must be boolean')
        if isinstance(values, dict) and "revision" in values:
            revision = values["revision"]
            if not isinstance(revision, str) or not revision.strip():
                errors.append(f"{section}.revision must be a non-empty string")

    blender = cfg.get("blender", {})
    if not isinstance(blender, dict):
        errors.append("blender must be a mapping if provided")
    else:
        expect_keys("blender", blender, {"enabled", "backend", "scenes", "require_installed", "modes",
                                         "resolution_percentage", "samples", "warmup_renders",
                                         "min_render_s", "sync_delay_s"}, errors)
        modes = blender.get("modes")
        if modes is not None and (not isinstance(modes, list) or not modes
                                  or any(m not in ("single", "all", "per_gpu") for m in modes)
                                  or len(set(modes)) != len(modes)):
            errors.append("blender.modes must be a non-empty list of unique values from single, all, per_gpu")
        percentage = blender.get("resolution_percentage")
        if percentage is not None and not (is_pos_int(percentage) and percentage <= 400):
            errors.append("blender.resolution_percentage must be an integer between 1 and 400")
        if blender.get("samples") is not None and not is_pos_int(blender["samples"]):
            errors.append("blender.samples must be a positive integer")
        if "warmup_renders" in blender and not is_nonneg_int(blender["warmup_renders"]):
            errors.append("blender.warmup_renders must be a non-negative integer")
        check_seconds("blender", blender, ("min_render_s", "sync_delay_s"), errors)
        if "enabled" in blender and not isinstance(blender["enabled"], bool):
            errors.append("blender.enabled must be true or false")
        if "require_installed" in blender and not isinstance(blender["require_installed"], bool):
            errors.append("blender.require_installed must be true or false")
        if blender.get("backend", "auto") not in {"auto", "cuda", "optix", "hip"}:
            errors.append("blender.backend must be one of auto, cuda, optix, hip")
        scenes = blender.get("scenes", [])
        if scenes is not None and (not isinstance(scenes, list) or not all(isinstance(x, str) for x in scenes)):
            errors.append("blender.scenes must be a list of strings")

    if errors:
        for err in errors:
            print(f"[CONFIG][ERROR] {err}", file=sys.stderr)
        sys.exit(1)

    print("[CONFIG] config.yaml validation passed")


if __name__ == "__main__":
    main()
