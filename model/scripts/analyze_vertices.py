#!/usr/bin/env python3
"""Probe current-vertex representations and causally interchange states after every layer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p not in ('', '.', _HERE)]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from data import resolve_device, seed_everything
from train import load_checkpoint
from synthdata.language import Language
from synthdata.storage import load_codebook
from vertex_analysis import run_analysis, save_analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--dataset', help='frozen dataset (default: checkpoint config)')
    parser.add_argument('--source-split', choices=('train', 'valid', 'test'), default='test',
                        help='source file; probe fit/dev/test are query-grouped within this file')
    parser.add_argument('--fit-per-vertex', type=int, default=200)
    parser.add_argument('--dev-per-vertex', type=int, default=50)
    parser.add_argument('--test-per-vertex', type=int, default=100)
    parser.add_argument('--max-samples', type=int, default=20000)
    parser.add_argument('--pairs', type=int, default=50)
    parser.add_argument('--probe-steps', type=int, default=100)
    parser.add_argument('--probe-l2', type=float, default=.001)
    parser.add_argument('--batch-size', type=int, default=32, help='activation extraction batch size')
    parser.add_argument('--random-controls', type=int, default=3)
    parser.add_argument('--rollouts', type=int, default=None,
                        help='first-next-vertex samples per pair/condition; default 4 for prefix-free, 0 for suffix/UD')
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--holdout-codewords', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fit-one-codeword', action='store_true',
                        help='fit/dev endpoints use only the first listed codeword per vertex; hold out all other forms')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--out-dir')
    args = parser.parse_args(argv)
    if args.fit_one_codeword and not args.holdout_codewords:
        parser.error('--fit-one-codeword requires --holdout-codewords')
    for name in ('fit_per_vertex', 'dev_per_vertex', 'test_per_vertex', 'max_samples', 'pairs',
                 'probe_steps', 'batch_size', 'random_controls', 'cpu_threads'):
        if getattr(args, name) < 1: parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.probe_l2 < 0 or args.temperature <= 0 or (args.rollouts is not None and args.rollouts < 0):
        parser.error('probe-l2 and rollouts must be nonnegative; temperature must be positive')
    out = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).resolve().parent / f'vertex_analysis_seed{args.seed}'
    if (out / 'vertex_analysis.json').exists(): parser.error('Output report already exists; choose another --out-dir')
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device); seed_everything(args.seed)
    model, cfg, checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    dataset = Path(args.dataset) if args.dataset else cfg.resolved_dataset_dir()
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    task = manifest['config'].get('task', {})
    if task.get('type') != 'path-qa' or task.get('cot_mode', 'none') != 'none':
        parser.error('Use a no-CoT path-QA dataset')
    expected = checkpoint.get('dataset_config_hash')
    actual = manifest.get('dataset_fingerprint', manifest.get('config_hash'))
    if expected is not None and expected != actual:
        parser.error('Dataset identity differs from the trained checkpoint; use its original dataset')
    graph, books, walk_len = load_codebook(dataset)
    language = Language(graph, books, walk_len)
    source = dataset / f'{args.source_split}.jsonl'
    if model.cfg.vocab_size != 6: parser.error('Checkpoint must have the six-token QA vocabulary')
    report, pairs, probes = run_analysis(model, language, source,
        caps=(args.fit_per_vertex, args.dev_per_vertex, args.test_per_vertex),
        n_pairs=args.pairs, seed=args.seed, batch_size=args.batch_size, max_samples=args.max_samples,
        probe_steps=args.probe_steps, l2=args.probe_l2, rollouts=args.rollouts,
        random_controls=args.random_controls, temperature=args.temperature, device=device,
        holdout_codewords=args.holdout_codewords, fit_one_codeword=args.fit_one_codeword)
    digest = hashlib.sha256()
    with source.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''): digest.update(chunk)
    report.update(checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_step=checkpoint.get('step'),
                  dataset=str(dataset.resolve()), source_sha256=digest.hexdigest(),
                  dataset_fingerprint=actual, model=cfg.model.to_dict(), options=vars(args),
                  device=str(device), probe_fit_device='cpu', code_certification=language.certify().to_dict())
    path = save_analysis(out, report, pairs, probes)
    for row in report['layers']:
        score = row['probe']['test']['accuracy_pct']
        effect = row['interchange']['vertex_subspace']['delta_logprob_margin']['mean']
        print(f"layer {row['layer']:2}  vertex probe {score:.2f}%  rank {row['subspace_rank']:2}  donor-preference effect {effect:+.4f}")
    print(f'report  {path}')
    print(f'pairs   {out / "interchange_pairs.jsonl"}')
    return 0


if __name__ == '__main__': raise SystemExit(main())
