"""Next-vertex probes and fixed-boundary final-block steering for prefix codes."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import torch
from vertex_analysis import (TOK, collect_prefixes, capture_states, fit_probe,
                             evaluate_probe, score_candidates, _summary)


def aggregate_words(log_scores, owners, first_bits):
    """Joint log mass of next vertex and first bit; sum ALL assigned codewords."""
    mass = torch.full((36, 2), -torch.inf)
    for score, vertex, bit in zip(log_scores, owners, first_bits):
        mass[vertex, bit] = torch.logaddexp(mass[vertex, bit], score.cpu())
    return mass


def reweight_final(mass, original_bits, patched_bits):
    # Only the first-bit likelihood changes under a final-block boundary patch.
    return (mass + (patched_bits - original_bits)[None]).logsumexp(1)


@torch.no_grad()
def readout(model, h, device):
    return model.lm_head(model.norm(h.to(device))).float().log_softmax(-1).cpu()


def run_next_analysis(model, language, source, out_dir, *, caps=(20, 5, 10),
                      max_samples=20000, batch_size=8, probe_steps=100, pairs=50,
                      alphas=(0., .05, .1, .25, .5, 1., 2.), seed=0, device='cpu',
                      provenance=None):
    if model.training: raise ValueError('Frozen analysis requires model.eval()')
    if not language.certify().code.prefix_free:
        raise ValueError('Next-vertex mass and first-bit steering require prefix-free codes')
    if min(batch_size, probe_steps, pairs) < 1 or not alphas or any(a < 0 for a in alphas):
        raise ValueError('Invalid analysis size or steering strength')
    out = Path(out_dir)
    if out.exists(): raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    groups, sampling = collect_prefixes(source, language, caps, seed, model.cfg.context_len,
                                        max_samples, holdout_codewords=False)
    # Study continuation, not endpoints that already reached the final destination.
    groups = {g: [r for r in rows if r.vertex != r.query[-1]] for g, rows in groups.items()}
    if any(not rows for rows in groups.values()): raise ValueError('Empty continuation group')
    sampling['continuation_counts'] = {g: len(rows) for g, rows in groups.items()}
    sampling['continuation_sha256'] = {g: hashlib.sha256(json.dumps([asdict(r) for r in rows], sort_keys=True).encode()).hexdigest()
                                      for g, rows in groups.items()}
    states = {g: capture_states(model, [r.text for r in rows], batch_size, device) for g, rows in groups.items()}
    words = [w for book in language.codebooks.books for w in book]
    owners = [v for v, book in enumerate(language.codebooks.books) for _ in book]
    bits = [int(w[0]) for w in words]
    masses = {}; labels = {}; base_bits = {}
    prefix_records = []
    for group, rows in groups.items():
        values = []
        for index, row in enumerate(rows):
            chunks = [score_candidates(model, row.text, words[k:k+batch_size], 0, None, device)
                      for k in range(0, len(words), batch_size)]
            values.append(aggregate_words(torch.cat(chunks), owners, bits))
            if (index + 1) % 50 == 0: print(f'{group}: scored all codewords for {index+1}/{len(rows)} prefixes', flush=True)
        masses[group] = torch.stack(values)
        vertex_logs = masses[group].logsumexp(2)
        labels[group] = vertex_logs.argmax(1)
        base_bits[group] = readout(model, states[group][:, -1], device)
        for index, row in enumerate(rows):
            prefix_records.append({**asdict(row), 'group': group, 'next_vertex': int(labels[group][index]),
                'log_vertex_bit_mass': [[None if not torch.isfinite(x) else float(x) for x in v] for v in masses[group][index]],
                'next_token_probs': base_bits[group][index].exp().tolist()})
    report = {'n_classes': 36, 'sampling': sampling, 'seed': seed, 'layers': [],
              'scope': 'Disjoint 6x6 prefix-free no-CoT; model weights frozen.',
              'label': 'Model argmax next-vertex mass, summed over ALL assigned codewords; conditional on a recognized next codeword, not reference next vertex.',
              'steering_site': 'Final complete block output at the fixed last-prefix position; no input bits or weights changed.',
              'selection': 'One test prefix per query; source mode and target vertex have uniform, opposite first-bit codebooks; baseline top token agrees; target observed in fit group at the same current vertex and is its legal neighbor.',
              'alphas': list(alphas), 'random_controls': 3,
              'steering': {'0_to_1': [], '1_to_0': []}, 'provenance': provenance or {},
              'label_class_counts': {g: torch.bincount(y, minlength=36).tolist() for g, y in labels.items()},
              'limits': ['Probe fitting excludes test semantic queries, but these are model behavior labels, not proof of a discrete plan.',
                         'Final-layer steering directly changes only next-token probabilities; full-codeword probabilities are reweighted analytically by their first bit.',
                         'A bit flip is next-bit control, not necessarily control of a specific vertex.',
                         'Probe contrasts may encode output-bit preference; direct-output and matched-norm random controls test this alternative.',
                         'Steering effects use a selected same-current-vertex subset, not all queries.']}
    fit_majority = int(torch.bincount(labels['fit'], minlength=36).argmax())
    report['majority_baseline_test_pct'] = 100 * float((labels['test'] == fit_majority).float().mean())
    probes = []; rng = torch.Generator().manual_seed(seed)
    for layer in range(len(model.blocks)):
        probe = fit_probe(states['fit'][:, layer], labels['fit'], steps=probe_steps)
        shuffled = fit_probe(states['fit'][:, layer], labels['fit'][torch.randperm(len(labels['fit']), generator=rng)], steps=probe_steps)
        stats = {g: evaluate_probe(probe, states[g][:, layer], labels[g]) for g in groups}
        stats['shuffled_test'] = evaluate_probe(shuffled, states['test'][:, layer], labels['test'])
        report['layers'].append({'layer': layer+1, 'probe': stats})
        probes.append(probe)
        print(f"Layer {layer+1}: next-vertex probe {stats['test']['accuracy_pct']:.2f}%", flush=True)
    final_probe = probes[-1]
    report['probe_above_controls'] = report['layers'][-1]['probe']['test']['accuracy_pct'] > max(
        report['majority_baseline_test_pct'], report['layers'][-1]['probe']['shuffled_test']['accuracy_pct'])
    uniform_bit = {v: int(book[0][0]) for v, book in enumerate(language.codebooks.books)
                   if len({w[0] for w in book}) == 1}
    report['uniform_first_bit_vertices'] = uniform_bit
    candidates = list(range(len(groups['test']))); random.Random(seed).shuffle(candidates)
    chosen = []; used_queries = set(); direction_counts = Counter()
    if report['probe_above_controls']:
        for index in candidates:
            row = groups['test'][index]; src = int(labels['test'][index])
            if row.query in used_queries or src not in uniform_bit or not language.graph.is_edge(row.vertex, src): continue
            bit = uniform_bit[src]; direction = f'{bit}_to_{1-bit}'
            if direction_counts[direction] >= (pairs+1)//2: continue
            if int(base_bits['test'][index].argmax()) != bit: continue
            targets = sorted({int(labels['fit'][j]) for j, other in enumerate(groups['fit'])
                              if other.vertex == row.vertex and uniform_bit.get(int(labels['fit'][j])) == 1-bit
                              and language.graph.is_edge(row.vertex, int(labels['fit'][j]))})
            if not targets: continue
            target = random.Random(seed+index).choice(targets)
            chosen.append((index, src, target, bit, direction)); used_queries.add(row.query)
            direction_counts[direction] += 1
            if len(chosen) == pairs: break
    report['selected_pairs'] = dict(direction_counts)
    records = []; analytical_errors = []
    for number, (index, src, target, bit, direction) in enumerate(chosen):
        h = states['test'][index, -1]; row = groups['test'][index]
        base = base_bits['test'][index]; mass = masses['test'][index]
        original_vertex = mass.logsumexp(1)
        d = final_probe['weight'][target] - final_probe['weight'][src]
        d = d / d.norm().clamp_min(1e-12)
        output_direction = ((model.lm_head.weight[1-bit] - model.lm_head.weight[bit]) * model.norm.weight).detach().float().cpu()
        output_direction /= output_direction.norm().clamp_min(1e-12)
        random_dirs = torch.randn(3, len(h), generator=rng)
        random_dirs /= random_dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
        pair = {'recipient': asdict(row), 'source_vertex': src, 'target_vertex': target,
                'direction': direction, 'original_next_token_probs': base.exp().tolist(),
                'original_log_vertex_mass': original_vertex.tolist(), 'outcomes': []}
        for name, vectors in [('probe_contrast', d[None]), ('random', random_dirs), ('output_direction', output_direction[None])]:
            for alpha in alphas:
                patches = h[None] + float(alpha) * h.norm() * vectors
                predictions = readout(model, patches, device)
                for repeat, prediction in enumerate(predictions):
                    vlogs = reweight_final(mass, base[:2], prediction[:2])
                    pmode = int((patches[repeat] @ final_probe['weight'].T + final_probe['bias']).argmax())
                    item = {'condition': name, 'alpha': float(alpha), 'repeat': repeat,
                            'target_bit_probability': float(prediction[1-bit].exp()),
                            'original_target_bit_probability': float(base[1-bit].exp()),
                            'delta_target_bit_probability': float(prediction[1-bit].exp()-base[1-bit].exp()),
                            'delta_target_bit_logodds': float((prediction[1-bit]-prediction[bit])-(base[1-bit]-base[bit])),
                            'bit_flip_pct': 100. * (int(prediction.argmax()) == 1-bit),
                            'target_vertex_probability': float(vlogs[target].exp()),
                            'original_target_vertex_probability': float(original_vertex[target].exp()),
                            'target_vertex_mode_pct': 100. * (int(vlogs.argmax()) == target),
                            'probe_target_pct': 100. * (pmode == target),
                            'recognized_codeword_mass': float(vlogs.logsumexp(0).exp()),
                            'patch_l2': float((patches[repeat]-h).norm())}
                    pair['outcomes'].append(item)
                    if number == 0 and name == 'probe_contrast' and alpha == alphas[-1]:
                        actual = score_candidates(model, row.text, words[:min(4,len(words))], len(model.blocks)-1, patches[repeat], device)
                        before = score_candidates(model, row.text, words[:len(actual)], 0, None, device)
                        expected = before + (prediction[:2]-base[:2])[torch.tensor(bits[:len(actual)])]
                        analytical_errors.append(float((actual-expected).abs().max()))
        records.append(pair)
    report['analytical_reweight_max_error'] = max(analytical_errors) if analytical_errors else None
    if analytical_errors and max(analytical_errors) > .001:
        raise ValueError('Analytical final-layer reweighting failed actual-forward validation')
    for direction in report['steering']:
        subset = [p for p in records if p['direction'] == direction]
        for name in ('probe_contrast', 'random', 'output_direction'):
            for alpha in alphas:
                values = [[o for o in p['outcomes'] if o['condition']==name and o['alpha']==alpha] for p in subset]
                metrics = ('target_bit_probability','delta_target_bit_probability','delta_target_bit_logodds',
                           'bit_flip_pct','target_vertex_probability','original_target_vertex_probability',
                           'target_vertex_mode_pct','probe_target_pct','patch_l2','recognized_codeword_mass')
                stats = {m: _summary([sum(o[m] for o in v)/len(v) for v in values], seed) for m in metrics}
                report['steering'][direction].append({'condition':name,'alpha':float(alpha),'n_pairs':len(subset),'metrics':stats})
    (out/'next_vertex_analysis.json').write_text(json.dumps(report, indent=2)+'\n',encoding='utf-8')
    (out/'prefix_labels.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in prefix_records),encoding='utf-8')
    (out/'steering_pairs.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in records),encoding='utf-8')
    torch.save(probes, out/'next_vertex_probes.pt')
    lines = ['# Next-vertex probing and final-layer steering', '', report['label'], '',
             '| Layer | Fit accuracy | Dev accuracy | Test accuracy | Shuffled test |', '|---|---|---|---|---|']
    for layer in report['layers']:
        p=layer['probe']; lines.append('| '+str(layer['layer'])+' | '+' | '.join(f"{p[g]['accuracy_pct']:.2f}%" for g in ('fit','dev','test','shuffled_test'))+' |')
    lines += ['',f"Fit-majority baseline on test: {report['majority_baseline_test_pct']:.2f}%.", '',
              '| Direction | Condition | Alpha | Pairs | Bit flip % | Target vertex mode % |', '|---|---|---|---|---|---|']
    for direction, rows in report['steering'].items():
        for r in rows:
            def fmt(m):
                v=r['metrics'][m]['mean']; return 'n/a' if v is None else f'{v:.2f}'
            lines.append(f"| {direction} | {r['condition']} | {r['alpha']} | {r['n_pairs']} | {fmt('bit_flip_pct')} | {fmt('target_vertex_mode_pct')} |")
    lines += ['', '## Limits', '']+['- '+s for s in report['limits']]
    (out/'next_vertex_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(13,4),layout='constrained'); FigureCanvasAgg(fig); axes=fig.subplots(1,3)
    for g in ('test','shuffled_test'):
        axes[0].plot([r['layer'] for r in report['layers']], [r['probe'][g]['accuracy_pct'] for r in report['layers']],marker='o',label=g)
    axes[0].axhline(report['majority_baseline_test_pct'],linestyle=':',color='gray',label='majority')
    axes[0].set(xlabel='Layer',ylabel='Next-vertex probe accuracy (%)');axes[0].legend()
    for ax, direction in zip(axes[1:],report['steering']):
        for name in ('probe_contrast','random','output_direction'):
            rs=[r for r in report['steering'][direction] if r['condition']==name]
            ax.plot([r['alpha'] for r in rs],[r['metrics']['bit_flip_pct']['mean'] for r in rs],marker='o',label=name)
        ax.set(title=direction,xlabel='Patch norm / representation norm',ylabel='Actual next-token flip (%)');ax.legend(fontsize=8)
    fig.savefig(out/'next_vertex_summary.png',dpi=160)
    print(f'Report: {out / "next_vertex_analysis.json"}',flush=True)
    return report
