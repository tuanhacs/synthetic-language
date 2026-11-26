#!/usr/bin/env python3
"""Server sweep: one semantic QA pool, nested train subsets, prefix/suffix/UD."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_config(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and yaml.safe_load(path.read_text()) != document:
        raise ValueError(f"existing configuration differs: {path}; choose another --output-root")
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def run(script: str, arguments: list[str], log: Path, dry_run: bool) -> None:
    command = [sys.executable, "-B", "-u", str(ROOT / script), *map(str, arguments)]
    print("\n>>> " + " ".join(command), flush=True)
    if dry_run:
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("pool", "all"), default="all")
    ap.add_argument("--code-types", nargs="+", choices=("prefix", "suffix", "ud"), default=["prefix", "suffix"])
    ap.add_argument("--paired-reversal", action="store_true",
                    help="suffix codewords/train/valid reverse prefix exactly; evaluate natural and reversed tests")
    ap.add_argument("--ud-pool", type=Path, default=ROOT / "data/codeword_pools/hard_ud_codebook_200.json")
    ap.add_argument("--pool-train-pairs", type=int, default=3_000_000)
    ap.add_argument("--train-min", type=int, default=600_000)
    ap.add_argument("--train-max", type=int, default=2_000_000)
    ap.add_argument("--train-step", type=int, default=200_000)
    ap.add_argument("--valid-query-pairs", type=int, default=100_000)
    ap.add_argument("--test-query-pairs", type=int, default=100_000)
    ap.add_argument("--qa-mode", choices=("iid", "heldout", "cross-region"), default="cross-region")
    ap.add_argument("--assignment", choices=("disjoint", "overlap"), default="overlap")
    ap.add_argument("--cot-mode", choices=("none", "segments"), default="segments")
    ap.add_argument("--allow-repeats", action="store_true",
                    help="allow cycles inside QA segments; semantic/CoT success does not require simple paths")
    ap.add_argument("--train-noise", action="store_true", help="enable train-only occurrence noise (default rate 0.05)")
    ap.add_argument("--train-noise-rate", type=float, default=None, help="fraction of train examples; also enables noise")
    ap.add_argument("--train-noise-scope", choices=("query", "answer", "both"), default="both")
    ap.add_argument("--train-noise-codewords", type=int, nargs=2, default=None, metavar=("MIN", "MAX"))
    ap.add_argument("--train-noise-bits", type=int, nargs=2, default=None, metavar=("MIN", "MAX"))
    ap.add_argument("--train-noise-max-total-flips", type=int, default=None)
    ap.add_argument("--train-noise-max-attempts", type=int, default=100)
    ap.add_argument("--train-noise-seed", type=int, default=0)
    ap.add_argument("--train-noise-mode", choices=("random", "recoverable"), default="random",
                    help="recoverable: query-only, certifies uniqueness at the total flip budget")
    ap.add_argument("--test-noise", action="store_true", help="add noisy-query test after the ordinary clean test")
    ap.add_argument("--test-noise-rate", type=float, default=None, help="also enables noisy-query test; default 1.0")
    ap.add_argument("--test-noise-codewords", type=int, nargs=2, default=None, metavar=("MIN", "MAX"))
    ap.add_argument("--test-noise-bits", type=int, nargs=2, default=None, metavar=("MIN", "MAX"))
    ap.add_argument("--test-noise-max-total-flips", type=int, default=None)
    ap.add_argument("--test-noise-max-attempts", type=int, default=100)
    ap.add_argument("--test-noise-seed", type=int, default=0)
    ap.add_argument("--test-noise-mode", choices=("random", "recoverable"), default="random")
    ap.add_argument("--grid-size", type=int, default=6)
    ap.add_argument("--power-x", type=int, default=5,
                    help="codebook power for prefix/suffix encodings")
    ap.add_argument("--query-min", type=int, default=2)
    ap.add_argument("--query-max", type=int, default=4)
    ap.add_argument("--segment-min", type=int, default=2)
    ap.add_argument("--segment-max", type=int, default=14)
    ap.add_argument("--region-overlap-rows", type=int, default=2)
    ap.add_argument("--heldout-pairs", default="3-16,7-21,10-35")
    ap.add_argument("--k-min", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--shared-codewords", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=None,
                    help="training RNG seed only; data/codebooks/evaluation retain --seed")
    ap.add_argument("--encoding-seed", type=int, default=0)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=20_000)
    ap.add_argument("--lr-decay-steps", type=int, default=None,
                    help="reach minimum LR at this absolute step, then hold (default: max-steps)")
    ap.add_argument("--lr-scheduler", choices=("cosine", "plateau"), default="cosine")
    ap.add_argument("--lr-plateau-factor", type=float, default=0.5)
    ap.add_argument("--lr-plateau-patience", type=int, default=4,
                    help="tolerated bad validation checks before an LR reduction")
    ap.add_argument("--lr-plateau-threshold", type=float, default=0.0001,
                    help="minimum absolute validation improvement in bits/token")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--early-stopping-patience", type=int, default=0)
    ap.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--eval-samples", type=int, default=1000)
    ap.add_argument("--gen-batch-size", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--output-root", type=Path)
    ap.add_argument("--latent-pool", type=Path, help="optional existing shared latent pool")
    ap.add_argument("--wandb", action="store_true", help="enable online W&B tracking for each train/eval run")
    ap.add_argument("--wandb-mode", choices=("disabled", "online", "offline"), default=None)
    ap.add_argument("--wandb-project", default="synthetic-language")
    ap.add_argument("--wandb-entity", default=None)
    ap.add_argument("--wandb-group", default=None)
    ap.add_argument("--wandb-tags", nargs="+", default=[])
    ap.add_argument("--dry-run", action="store_true", help="print commands without generating files or starting jobs")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    args = ap.parse_args(argv)
    args.code_types = list(dict.fromkeys(args.code_types))
    if args.paired_reversal and "ud" in args.code_types:
        ap.error("--paired-reversal supports prefix/suffix only, not UD")
    wandb_mode = args.wandb_mode or ("online" if args.wandb else "disabled")
    if "ud" in args.code_types and args.stage != "pool" and not args.ud_pool.is_file():
        ap.error(f"UD codeword pool not found: {args.ud_pool}")
    for name in ("pool_train_pairs", "train_min", "train_max", "train_step",
                 "valid_query_pairs", "test_query_pairs", "max_steps", "batch_size",
                 "eval_every", "checkpoint_every", "eval_samples", "gen_batch_size"):
        if getattr(args, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    if not args.train_min <= args.train_max <= args.pool_train_pairs:
        ap.error("require train-min <= train-max <= pool-train-pairs")
    if (args.train_max - args.train_min) % args.train_step:
        ap.error("train-max must be reachable from train-min using train-step")
    if min(args.d_model, args.n_layers, args.n_heads) <= 0 or args.d_model % args.n_heads:
        ap.error("model dimensions must be positive and d-model divisible by n-heads")
    if args.lr <= 0 or args.temperature <= 0:
        ap.error("lr and temperature must be positive")
    if args.eval_batches < 1 or args.early_stopping_patience < 0:
        ap.error("validation intervals/batches must be positive and patience non-negative")
    if args.lr_decay_steps is not None and args.lr_decay_steps <= min(100, args.max_steps):
        ap.error("lr-decay-steps must be greater than warmup (min(100, max-steps))")
    if args.lr_scheduler == "plateau" and args.lr_decay_steps is not None:
        ap.error("omit --lr-decay-steps when using --lr-scheduler plateau")
    if not 0 < args.lr_plateau_factor < 1 or args.lr_plateau_patience < 0:
        ap.error("plateau factor must be between 0 and 1; plateau patience must be non-negative")
    if not 0 <= args.lr_plateau_threshold < float("inf"):
        ap.error("plateau threshold must be finite and non-negative")
    if not 0 <= args.early_stopping_min_delta < float("inf"):
        ap.error("early stopping min-delta must be finite and non-negative")
    train_noise = None
    if args.train_noise or args.train_noise_rate is not None or args.train_noise_mode != "random":
        train_noise = {"sample_rate": args.train_noise_rate if args.train_noise_rate is not None else 0.05,
                       "scope": args.train_noise_scope,
                       "codeword_occurrences": args.train_noise_codewords or ([1, 1] if args.train_noise_mode == "recoverable" else [1, 3]),
                       "bit_flips_per_occurrence": args.train_noise_bits or ([1, 1] if args.train_noise_mode == "recoverable" else [1, 2]),
                       "seed": args.train_noise_seed}
        if args.train_noise_mode == "recoverable":
            train_noise.update(mode="recoverable", scope="query")
        if args.train_noise_max_total_flips is not None:
            train_noise["max_total_flips"] = args.train_noise_max_total_flips
        if args.train_noise_max_attempts != 100:
            train_noise["max_attempts"] = args.train_noise_max_attempts
    test_noise = None
    if args.test_noise or args.test_noise_rate is not None or args.test_noise_mode != "random":
        test_noise = {"sample_rate": args.test_noise_rate if args.test_noise_rate is not None else 1.0,
                      "codeword_occurrences": args.test_noise_codewords or ([1, 1] if args.test_noise_mode == "recoverable" else [1, 3]),
                      "bit_flips_per_occurrence": args.test_noise_bits or ([1, 1] if args.test_noise_mode == "recoverable" else [1, 2]),
                      "seed": args.test_noise_seed}
        if args.test_noise_mode == "recoverable":
            test_noise.update(mode="recoverable")
        if args.test_noise_max_total_flips is not None:
            test_noise["max_total_flips"] = args.test_noise_max_total_flips
        if args.test_noise_max_attempts != 100:
            test_noise["max_attempts"] = args.test_noise_max_attempts
    sizes = list(range(args.train_min, args.train_max + 1, args.train_step))
    # Always establish prefix as the assignment-slot reference, even for a
    # suffix/UD-only worker. Independent workers can share a pre-created pool.
    pairs = []
    if args.qa_mode == "heldout":
        try:
            pairs = [list(map(int, pair.split("-"))) for pair in args.heldout_pairs.split(",")]
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError()
        except ValueError:
            ap.error("--heldout-pairs must look like 3-16,7-21,10-35")
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
                if key not in ("stage", "dry_run", "output_root", "code_types", "ud_pool")
                and not key.startswith(("wandb", "test_noise"))}
    for key in list(settings):
        if key.startswith("train_noise"):
            settings.pop(key)
    if train_noise is not None:
        settings["train_noise"] = train_noise
    # Preserve settings identity for existing step-only sweeps with all new
    # options disabled/defaulted.
    for key, default in (("power_x", 5), ("lr_scheduler", "cosine"), ("lr_plateau_factor", 0.5),
                         ("lr_plateau_patience", 4), ("lr_plateau_threshold", 0.0001),
                         ("allow_repeats", False), ("paired_reversal", False), ("train_seed", None), ("lr_decay_steps", None), ("eval_batches", 20),
                         ("early_stopping_patience", 0), ("early_stopping_min_delta", 0.0)):
        if settings[key] == default:
            settings.pop(key)
    tag = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    out = args.output_root or ROOT / "model" / "outputs" / "path_qa_sweeps" / (
        f"{args.qa_mode}_{args.assignment}_q{args.query_min}-{args.query_max}_{args.cot_mode}_{tag}"
    )
    out = out.resolve()
    pool = args.latent_pool.resolve() if args.latent_pool else out / "latent_pool"
    print(f"Output: {out}\nLatent pool: {pool}\nTrain pair budgets: {sizes}")
    print(f"Runs: {len(sizes)} x {len(args.code_types)} = {len(sizes) * len(args.code_types)}")

    task = {
        "type": "path-qa", "cot_mode": args.cot_mode,
        "query_len": [args.query_min, args.query_max],
        "segment_len": [args.segment_min, args.segment_max], "path_trials": 1000,
        "split_mode": {"iid": "iid", "heldout": "held-out-pairs", "cross-region": "cross-region"}[args.qa_mode],
        "pair_direction": "unordered", "held_out_pairs": pairs,
        "region_overlap_rows": args.region_overlap_rows,
    }
    if args.allow_repeats:
        task["allow_repeats"] = True

    def data_config(kind: str) -> dict:
        language = {
            "graph": f"grid-{args.grid_size}x{args.grid_size}",
            "code": {"type": f"{kind}-free", "base_size": 3,
                     "depth_range": [1, 4], "power_x": args.power_x},
            "k": [args.k_min, args.k_max],
            "assignment": "arbitrary-overlap" if args.assignment == "overlap" else "disjoint-random",
        }
        if kind == "ud":
            language["code"] = {"type": "ud"}
            language["codeword_pool_file"] = str(args.ud_pool.resolve())
        if args.assignment == "overlap":
            language["overlap"] = {"support_size": [2, 4], "shared_codewords": args.shared_codewords,
                                   "max_restarts": 100, "candidate_trials": 10_000}
        result = {"language": language,
                "data": {"seed": args.seed, "context_len": "auto",
                         "pool_query_pairs": args.pool_train_pairs + args.valid_query_pairs + args.test_query_pairs},
                "task": task}
        if train_noise is not None:
            result["data"]["train_noise"] = train_noise
        return result

    # Validate before starting an expensive pool generation.
    sys.path.insert(0, str(ROOT / "data"))
    from synthdata.config import parse_config
    from synthdata.graphs import graph_from_spec
    from synthdata.qa_latent import semantic_config
    from synthdata.tokenizer import QA_PACKING_VERSION
    from synthdata.config import TrainNoiseConfig
    if test_noise is not None:
        TrainNoiseConfig(scope="query", **{
            key: tuple(value) if isinstance(value, list) else value for key, value in test_noise.items()})
    canonical = parse_config(data_config("prefix"))
    for kind in args.code_types:
        parse_config(data_config(kind))
    if not args.dry_run:
        write_config(out / "sweep_settings.yaml", settings)
        for kind in dict.fromkeys(["prefix", *args.code_types]):
            write_config(out / "configs" / f"data_{kind}.yaml", data_config(kind))
    pool_config = out / "configs" / "data_prefix.yaml"
    if not (pool / "manifest.json").exists():
        run("data/scripts/gen_qa_latent.py", [str(pool_config), "--out", str(pool),
            "--train-query-pairs", str(args.pool_train_pairs),
            "--valid-query-pairs", str(args.valid_query_pairs),
            "--test-query-pairs", str(args.test_query_pairs),
            "--checkpoints", *map(str, sorted(set(sizes + [args.pool_train_pairs])))],
            out / "logs" / "pool.log", args.dry_run)
    elif not args.dry_run:
        manifest = json.loads((pool / "manifest.json").read_text())
        if (manifest["semantic_config"] != semantic_config(graph_from_spec(canonical.language.graph), canonical.task)
                or manifest["seed"] != args.seed
                or manifest["requested_query_pairs"]["valid"] != args.valid_query_pairs
                or manifest["requested_query_pairs"]["test"] != args.test_query_pairs
                or manifest["stats"]["train"]["query_pair_occurrences"] < args.pool_train_pairs):
            raise ValueError("existing latent pool differs from the requested experiment")
        print("Reusing existing latent pool.")
    if args.stage == "pool":
        return 0

    template = out / "datasets" / "prefix" / str(sizes[0]) / "codebook.json"
    references = {}
    # Prepare prefix once if this worker trains only suffix/UD.
    kinds = ["prefix", *[kind for kind in dict.fromkeys(args.code_types) if kind != "prefix"]]
    for kind in kinds:
        for count in sizes if kind in args.code_types or args.paired_reversal else sizes[:1]:
            name = f"{kind}_{count}pairs"
            dataset = out / "datasets" / kind / str(count)
            source_config = out / "configs" / f"data_{kind}.yaml"
            generation_args = [str(source_config), "--out", str(dataset),
                               "--latent-pool", str(pool), "--train-query-pairs", str(count),
                               "--encoding-seed", str(args.encoding_seed), "--entropy-samples", "0"]
            if kind != "prefix":
                generation_args += ["--assignment-template", str(template)]
            data_script = "data/scripts/gen_dataset.py"
            if args.paired_reversal and kind == "suffix":
                data_script = "data/scripts/gen_qa_reversed.py"
                generation_args = [str(source_config), "--out", str(dataset),
                                   "--prefix-dataset", str(out / "datasets" / "prefix" / str(count)),
                                   "--latent-pool", str(pool), "--encoding-seed", str(args.encoding_seed)]
            if not (dataset / "manifest.json").exists():
                run(data_script, generation_args,
                    out / "logs" / f"{name}_data.log", args.dry_run)
            if args.dry_run:
                context = 0  # context is measured after actual encoding
            else:
                manifest = json.loads((dataset / "manifest.json").read_text())
                provenance = manifest["stats"]["latent_pool"]
                pool_manifest = json.loads((pool / "manifest.json").read_text())
                if (provenance["source_sha256"] != pool_manifest["sha256"] or
                        provenance["encoding_seed"] != args.encoding_seed or
                        provenance["train_query_pairs_requested"] != count or
                        manifest["config"] != parse_config(data_config(kind)).to_dict()):
                    raise ValueError(f"existing encoded dataset differs: {dataset}")
                # Every size must use identical codebooks and fixed encoded eval splits.
                reference = tuple(digest(dataset / filename)
                                  for filename in ("codebook.json", "valid.jsonl", "test.jsonl"))
                if kind in references and references[kind] != reference:
                    raise ValueError(f"codebooks or fixed eval samples changed across {kind} train sizes")
                references[kind] = reference
                context = manifest["stats"]["recommended_context_len"]
                if args.paired_reversal and kind == "suffix":
                    reversal = manifest["stats"].get("reversal", {})
                    source = out / "datasets" / "prefix" / str(count)
                    if (reversal.get("prefix_sha256") != {
                            filename: digest(source / filename) for filename in
                            ("codebook.json", "train.jsonl", "valid.jsonl", "test.jsonl")} or
                            not (dataset / "test_reversed" / "manifest.json").exists()):
                        raise ValueError("reversed dataset/source identity mismatch or incomplete paired test")
            if kind not in args.code_types:
                continue
            run_dir = out / "runs" / name
            model_config = {
                "model": {"size": "base", "d_model": args.d_model, "n_layers": args.n_layers,
                          "n_heads": args.n_heads, "vocab_size": 6, "context_len": context},
                "data": {"dataset_dir": str(dataset), "mode": "frozen"},
                "train": {"max_steps": args.max_steps, "batch_size": args.batch_size,
                          "lr": args.lr, "warmup": min(100, args.max_steps), "log_every": 50,
                          "eval_every": args.eval_every, "checkpoint_every": args.checkpoint_every,
                          "seed": args.seed if args.train_seed is None else args.train_seed,
                          "resume": "auto", "device": "cuda", "out_dir": str(run_dir)},
                "eval": {"n_samples": args.eval_samples, "gen_batch_size": args.gen_batch_size,
                         "temperature": args.temperature, "seed": args.seed, "max_len": context},
            }
            model_path = out / "configs" / f"model_{name}.yaml"
            if wandb_mode != "disabled":
                model_config["wandb"] = {
                    "mode": wandb_mode, "project": args.wandb_project,
                    "entity": args.wandb_entity, "group": args.wandb_group or out.name,
                    "name": name, "tags": list(dict.fromkeys([
                        *args.wandb_tags, kind, args.qa_mode, args.assignment, args.cot_mode,
                    ])),
                }
            for key, default in (("lr_scheduler", "cosine"), ("lr_plateau_factor", 0.5),
                                 ("lr_plateau_patience", 4), ("lr_plateau_threshold", 0.0001),
                                 ("lr_decay_steps", None), ("eval_batches", 20),
                                 ("early_stopping_patience", 0), ("early_stopping_min_delta", 0.0)):
                if getattr(args, key) != default:
                    model_config["train"][key] = getattr(args, key)
            if not args.dry_run:
                write_config(model_path, model_config)
            trained = run_dir / "training_complete.json"
            if trained.exists() and json.loads(trained.read_text()).get("qa_packing") != QA_PACKING_VERSION:
                raise ValueError(
                    f"completed run {run_dir} predates whole-sample QA packing; "
                    "choose a new --output-root (the latent pool can be reused)"
                )
            if not (trained.exists() and (run_dir / "best.pt").exists()):
                run("model/scripts/train.py", [str(model_path)], out / "logs" / f"{name}_train.log", args.dry_run)
                if not args.dry_run:
                    summary_path = run_dir / "train_summary.json"
                    completion = json.loads(summary_path.read_text()) if summary_path.exists() else {"max_steps": args.max_steps}
                    completion["qa_packing"] = QA_PACKING_VERSION
                    trained.write_text(json.dumps(completion) + "\n")
            else:
                print(f"Training already completed: {name}")
            evaluated = run_dir / "evaluation_complete.json"
            if not (evaluated.exists() and (run_dir / "eval_report.json").exists()):
                run("model/scripts/evaluate.py", [str(run_dir / "best.pt"), "--dataset", str(dataset),
                    "--device", "cuda", "--n-samples", str(args.eval_samples),
                    "--gen-batch-size", str(args.gen_batch_size), "--temperature", str(args.temperature),
                    *(["--eval-label", "natural"] if args.paired_reversal else [])],
                    out / "logs" / f"{name}_eval.log", args.dry_run)
                if not args.dry_run:
                    evaluated.write_text(json.dumps({"temperature": args.temperature}) + "\n")
            reversed_report_dir = run_dir / "eval_reversed"
            if args.paired_reversal and kind == "suffix":
                reversed_marker = reversed_report_dir / "evaluation_complete.json"
                if not (reversed_marker.exists() and (reversed_report_dir / "eval_report.json").exists()):
                    run("model/scripts/evaluate.py", [str(run_dir / "best.pt"),
                        "--dataset", str(dataset / "test_reversed"), "--out-dir", str(reversed_report_dir),
                        "--eval-label", "reversed", "--device", "cuda", "--n-samples", str(args.eval_samples),
                        "--gen-batch-size", str(args.gen_batch_size), "--temperature", str(args.temperature)],
                        out / "logs" / f"{name}_eval_reversed.log", args.dry_run)
                    if not args.dry_run:
                        reversed_marker.write_text(json.dumps({"temperature": args.temperature}) + "\n")
            noisy_report_dirs = {}
            if test_noise is not None:
                noisy_views = [("noisy_test", dataset, run_dir / "eval_noisy",
                                "natural" if args.paired_reversal else None)]
                if args.paired_reversal and kind == "suffix":
                    noisy_views.append(("reversed_noisy_test", dataset / "test_reversed",
                                        run_dir / "eval_reversed_noisy", "reversed"))
                for view, test_dataset, directory, label in noisy_views:
                    noisy_report_dirs[view] = directory
                    marker = directory / "evaluation_complete.json"
                    identity = {"test_noise": test_noise, "temperature": args.temperature,
                                "n_samples": args.eval_samples, "eval_seed": args.seed}
                    if not (marker.exists() and (directory / "eval_report.json").exists()
                            and json.loads(marker.read_text()) == identity):
                        run("model/scripts/evaluate.py", [str(run_dir / "best.pt"),
                            "--dataset", str(test_dataset), "--out-dir", str(directory),
                            "--device", "cuda", "--n-samples", str(args.eval_samples),
                            "--gen-batch-size", str(args.gen_batch_size), "--temperature", str(args.temperature),
                            "--test-noise", "--test-noise-rate", str(test_noise["sample_rate"]),
                            "--test-noise-codewords", *map(str, test_noise["codeword_occurrences"]),
                            "--test-noise-bits", *map(str, test_noise["bit_flips_per_occurrence"]),
                            "--test-noise-seed", str(test_noise["seed"]),
                            "--test-noise-mode", test_noise.get("mode", "random"),
                            *(["--test-noise-max-total-flips", str(test_noise["max_total_flips"])]
                              if "max_total_flips" in test_noise else []),
                            *(["--test-noise-max-attempts", str(test_noise["max_attempts"])]
                              if "max_attempts" in test_noise else []),
                            *(["--eval-label", label] if label else [])],
                            out / "logs" / f"{name}_{view}.log", args.dry_run)
                        if not args.dry_run:
                            marker.write_text(json.dumps(identity) + "\n")
            if not args.dry_run:
                report = json.loads((run_dir / "eval_report.json").read_text())
                metrics = report["generation"]["path_qa"]
                row = {
                    "code_type": kind, "train_pairs_requested": count,
                    "data_seed": args.seed, "encoding_seed": args.encoding_seed,
                    "train_seed": args.seed if args.train_seed is None else args.train_seed,
                    "eval_seed": args.seed,
                    "train_pairs_actual": manifest["stats"]["splits"]["train"]["query_pair_occurrences"],
                    "qa_mode": args.qa_mode, "assignment": args.assignment,
                    "cot_mode": args.cot_mode, "query_len": [args.query_min, args.query_max],
                    "allow_repeats": args.allow_repeats,
                    "d_model": args.d_model, "n_layers": args.n_layers, "n_heads": args.n_heads,
                    "temperature": args.temperature, "n_samples": metrics["n_samples"],
                    "decodable_pct": metrics["answer_decodable_pct"],
                    "success_pct": metrics["semantic_success_pct"],
                    "report": str(run_dir / "eval_report.json"),
                }
                train_summary_path = run_dir / "train_summary.json"
                for view, directory in noisy_report_dirs.items():
                    noisy_report = json.loads((directory / "eval_report.json").read_text())
                    noisy_metrics = noisy_report["generation"]["path_qa"]
                    row[view] = {"decodable_pct": noisy_metrics["answer_decodable_pct"],
                                 "success_pct": noisy_metrics["semantic_success_pct"],
                                 "n_samples": noisy_metrics["n_samples"],
                                 "test_noise": noisy_metrics.get("test_noise"),
                                 "report": str(directory / "eval_report.json")}
                if train_noise is not None:
                    row["train_noise"] = manifest["stats"]["train_noise"]
                if args.paired_reversal:
                    row["paired_reversal"] = True
                    if kind == "suffix":
                        reversed_report = json.loads((reversed_report_dir / "eval_report.json").read_text())
                        reverse_metrics = reversed_report["generation"]["path_qa"]
                        row["reversed_test"] = {
                            "decodable_pct": reverse_metrics["answer_decodable_pct"],
                            "success_pct": reverse_metrics["semantic_success_pct"],
                            "n_samples": reverse_metrics["n_samples"],
                            "report": str(reversed_report_dir / "eval_report.json"),
                        }
                train_summary = json.loads(train_summary_path.read_text()) if train_summary_path.exists() else {}
                row.update({key: train_summary.get(key) for key in (
                    "steps", "max_steps", "stopped_early",
                    "stop_reason", "best_valid_bits_per_token", "qa_packing",
                )})
                summary_path = out / "results.json"
                summary = json.loads(summary_path.read_text()) if summary_path.exists() else []
                summary = [r for r in summary if (r["code_type"], r["train_pairs_requested"]) != (kind, count)]
                summary.append(row)
                summary.sort(key=lambda r: (r["code_type"], r["train_pairs_requested"]))
                summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                print(f"Result {name}: decodable={row['decodable_pct']:.1f}% success={row['success_pct']:.1f}%")
    print(f"\nSweep complete. Reports: {out / 'runs'}; per-stage logs: {out / 'logs'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
