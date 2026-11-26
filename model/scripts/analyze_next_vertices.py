#!/usr/bin/env python3
"""Probe model-preferred next vertices and steer the final prefix representation."""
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
from next_vertex_analysis import run_next_analysis


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint');p.add_argument('--dataset',required=True);p.add_argument('--out-dir',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--max-samples',type=int,default=20000)
    p.add_argument('--fit-per-vertex',type=int,default=20);p.add_argument('--dev-per-vertex',type=int,default=5)
    p.add_argument('--test-per-vertex',type=int,default=10);p.add_argument('--pairs',type=int,default=50)
    p.add_argument('--probe-steps',type=int,default=100);p.add_argument('--cpu-threads',type=int,default=4)
    a=p.parse_args(argv)
    if min(a.batch_size,a.max_samples,a.fit_per_vertex,a.dev_per_vertex,a.test_per_vertex,a.pairs,a.probe_steps,a.cpu_threads)<1:
        p.error('Analysis counts must be positive')
    if Path(a.out_dir).exists():p.error('Choose a new output directory')
    torch.set_num_threads(a.cpu_threads);seed_everything(a.seed);device=resolve_device(a.device)
    model,cfg,checkpoint=load_checkpoint(a.checkpoint,device);model.eval()
    dataset=Path(a.dataset);manifest=json.loads((dataset/'manifest.json').read_text())
    task=manifest['config'].get('task',{})
    if task.get('type')!='path-qa' or task.get('cot_mode','none')!='none' or model.cfg.vocab_size!=6:
        p.error('Use the six-token no-CoT path-QA model and original dataset')
    actual=manifest.get('dataset_fingerprint',manifest.get('config_hash'))
    if checkpoint.get('dataset_config_hash') is not None and checkpoint['dataset_config_hash']!=actual:
        p.error('Checkpoint and dataset identity differ')
    graph,books,walk_len=load_codebook(dataset);language=Language(graph,books,walk_len)
    source=dataset/'test.jsonl';digest=hashlib.sha256()
    with source.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    report=run_next_analysis(model,language,source,a.out_dir,
        caps=(a.fit_per_vertex,a.dev_per_vertex,a.test_per_vertex),max_samples=a.max_samples,
        batch_size=a.batch_size,probe_steps=a.probe_steps,pairs=a.pairs,seed=a.seed,device=device,
        provenance={'checkpoint':str(Path(a.checkpoint).resolve()),'step':checkpoint.get('step'),
                    'dataset':str(dataset.resolve()),'dataset_fingerprint':actual,'source_sha256':digest.hexdigest(),
                    'options':vars(a),'model':cfg.model.to_dict(),'device':str(device)})
    print('Selected directions:',report['selected_pairs'])
    print('Analytical score check error:',report['analytical_reweight_max_error'])
    return 0


if __name__=='__main__':raise SystemExit(main())
