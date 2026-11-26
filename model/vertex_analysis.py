"""Frozen-model vertex probes and matched state interchange at block outputs.

Layer numbers in reports are one-based, after the complete transformer block.
No KV cache is used: every patched pass recomputes all downstream activations.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace, asdict
import hashlib
import json
from pathlib import Path
import random
import statistics

import torch
import torch.nn.functional as F

import _paths  # noqa: F401
from synthdata.qa import QASample
from synthdata.tokenizer import BitTokenizer

TOK = BitTokenizer(include_separator=True)


@dataclass(frozen=True)
class Prefix:
    query_bits: str
    query: tuple[int, ...]
    words: tuple[str, ...]
    walk: tuple[int, ...]
    source_line: int

    @property
    def vertex(self): return self.walk[-1]

    @property
    def word(self): return self.words[-1]

    @property
    def text(self): return self.query_bits + '_' + ''.join(self.words)


def query_group(query, seed):
    digest = hashlib.sha256(json.dumps([seed, list(query)]).encode()).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 10
    return 'fit' if bucket < 6 else 'dev' if bucket < 8 else 'test'


def collect_prefixes(path, language, caps, seed, context_len, max_samples,
                     holdout_codewords=True, fit_one_codeword=False):
    """Bounded per-class reservoirs; all occurrences of a query share a split."""
    if language.graph.n != 6 or not language.codebooks.certify(language.graph).pairwise_disjoint:
        raise ValueError('Vertex analysis requires disjoint codebooks on a 6x6 graph')
    if any(c < 1 for c in caps) or max_samples < 1:
        raise ValueError('Reservoir sizes and max_samples must be positive')
    capacities = dict(zip(('fit', 'dev', 'test'), caps))
    pools = {g: [[] for _ in range(36)] for g in capacities}
    seen = Counter(); rng = random.Random(seed); skipped = Counter()
    if fit_one_codeword and not holdout_codewords:
        raise ValueError('fit_one_codeword requires held-out codewords')
    heldout = {v: list(language.codebooks[v][1:] if fit_one_codeword else language.codebooks[v][-1:])
               for v in range(36) if holdout_codewords and len(language.codebooks[v]) > 1}
    max_word_len = language.codebooks.global_code().max_len
    with Path(path).open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle):
            if line_number >= max_samples: break
            if not line.strip(): continue
            sample = QASample.from_dict(json.loads(line))
            if sample.cot_segments_bits or sample.noised_bits is not None:
                raise ValueError('Use clean, no-CoT QA samples for vertex analysis')
            if len(sample.answer_cuts) != len(sample.answer_walk):
                raise ValueError('Missing or inconsistent answer boundary labels')
            if not all(language.graph.is_edge(a, b) for a, b in zip(sample.answer_walk, sample.answer_walk[1:])):
                raise ValueError('Analysis source contains an invalid reference walk')
            group = query_group(sample.query_vertices, seed)
            words = []; start = 0
            for vertex, end in zip(sample.answer_walk, sample.answer_cuts):
                word = sample.answer_bits[start:end]
                if word not in language.codebooks[vertex]:
                    raise ValueError('Reference codeword does not match its vertex')
                words.append(word); start = end
                if group != 'test' and word in heldout.get(vertex, ()):
                    skipped['heldout_codeword_fit_or_dev'] += 1; continue
                row = Prefix(sample.query_bits, sample.query_vertices, tuple(words),
                             sample.answer_walk[:len(words)], line_number)
                if len(row.text) + 1 + max_word_len > context_len:
                    skipped['insufficient_continuation_room'] += 1; continue
                key = group, vertex; seen[key] += 1
                bucket = pools[group][vertex]; cap = capacities[group]
                if len(bucket) < cap: bucket.append(row)
                else:
                    index = rng.randrange(seen[key])
                    if index < cap: bucket[index] = row
    result = {g: [r for bucket in buckets for r in bucket] for g, buckets in pools.items()}
    for group, buckets in pools.items():
        missing = [v for v, bucket in enumerate(buckets) if not bucket]
        if missing: raise ValueError(f'{group} lacks vertices {missing}; increase --max-samples')
    return result, {'counts': {g: [len(b) for b in buckets] for g, buckets in pools.items()},
                    'query_counts': {g: len({r.query for r in rows}) for g, rows in result.items()},
                    'selection_sha256': {g: hashlib.sha256(json.dumps([asdict(r) for r in rows], sort_keys=True).encode()).hexdigest()
                                         for g, rows in result.items()},
                    'heldout_codewords': heldout,
                    'fit_codewords': {v: [w for w in language.codebooks[v] if w not in heldout.get(v, ())] for v in range(36)},
                    'fit_one_codeword': fit_one_codeword, 'skipped': dict(skipped),
                    'grouping': 'SHA256 of semantic query + seed; 60/20/20 fit/dev/test buckets'}


@torch.no_grad()
def capture_states(model, texts, batch_size, device):
    """Capture only the last real token, never right padding or future tokens."""
    chunks = []
    for start in range(0, len(texts), batch_size):
        sequences = [TOK.encode(t, eos=False) for t in texts[start:start + batch_size]]
        width = max(map(len, sequences))
        if width > model.cfg.context_len: raise ValueError('Prefix exceeds model context')
        ids = torch.full((len(sequences), width), TOK.PAD, dtype=torch.long, device=device)
        ends = torch.tensor([len(s) - 1 for s in sequences], device=device)
        for i, seq in enumerate(sequences): ids[i, :len(seq)] = torch.tensor(seq, device=device)
        states = [None] * len(model.blocks); handles = []
        for index, block in enumerate(model.blocks):
            def hook(module, args, output, index=index):
                states[index] = output[torch.arange(len(sequences), device=device), ends].detach().float().cpu()
            handles.append(block.register_forward_hook(hook))
        try: model(ids)
        finally:
            for handle in handles: handle.remove()
        chunks.append(torch.stack(states, dim=1))
    return torch.cat(chunks)


def fit_probe(x, y, n_classes=36, steps=100, l2=.001):
    """Fit an L2-regularized linear softmax probe; return raw-activation weights."""
    x = x.detach().float().cpu(); y = y.long().cpu()
    mean = x.mean(0); scale = x.std(unbiased=False).clamp_min(1e-6)
    z = (x - mean) / scale
    weight = torch.zeros(n_classes, x.shape[1], requires_grad=True)
    bias = torch.zeros(n_classes, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=steps, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(z @ weight.T + bias, y) + l2 * weight.square().sum() / n_classes
        loss.backward(); return loss
    with torch.enable_grad(): optimizer.step(closure)
    raw_weight = weight.detach() / scale
    return {'weight': raw_weight, 'bias': bias.detach() - raw_weight @ mean,
            'l2': l2, 'max_iterations': steps}


def evaluate_probe(probe, x, y, classes=36):
    if not len(y): return {'n': 0, 'accuracy_pct': None, 'macro_accuracy_pct': None, 'confusion': None}
    pred = (x @ probe['weight'].T + probe['bias']).argmax(-1)
    matrix = torch.bincount(y * classes + pred, minlength=classes**2).reshape(classes, classes)
    totals = matrix.sum(1); present = totals > 0
    return {'n': len(y), 'accuracy_pct': 100 * (pred == y).float().mean().item(),
            'macro_accuracy_pct': 100 * (matrix.diag()[present] / totals[present]).mean().item(),
            'confusion': matrix.tolist(), 'class_counts': totals.tolist()}


def probe_basis(weight):
    """Only class-weight contrasts matter; the common softmax direction cancels."""
    centered = (weight - weight.mean(0)).double()
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    rank = min(weight.shape[0] - 1, int((singular > singular.max().clamp_min(1e-12) * 1e-5).sum()))
    return vh[:rank].T.float()


def interchange(recipient, donor, basis=None):
    if basis is None: return donor.clone()
    return recipient + ((donor - recipient) @ basis) @ basis.T


def _edit(row, index, vertex, word):
    words = list(row.words); words[index] = word
    walk = list(row.walk); walk[index] = vertex
    return replace(row, words=tuple(words), walk=tuple(walk))


def make_pairs(rows, language, n_pairs, seed, context_len):
    """Same query/common history; equal-length state edits; different-history same-state controls."""
    rng = random.Random(seed); ordered = list(rows); rng.shuffle(ordered)
    pairs = []; used_queries = set(); graph = language.graph; books = language.codebooks
    for b in ordered:
        if b.query in used_queries or len(b.walk) < 3 or b.query[1] in b.walk: continue
        p, c, v = b.walk[-3:]
        same = [_edit(b, -2, z, w) for z in graph.neighbors(p) if z != c and graph.is_edge(z, v)
                and z not in b.walk[:-2]
                and z != b.query[1] for w in books[z] if len(w) == len(b.words[-2])]
        if not same: continue
        donors = [_edit(b, -1, u, w) for u in graph.neighbors(c) if u != v and u != b.query[1]
                  and u not in b.walk[:-1]
                  for w in books[u] if len(w) == len(b.word)]
        rng.shuffle(donors)
        for a in donors:
            left = set(graph.neighbors(a.vertex)) - set(graph.neighbors(v))
            right = set(graph.neighbors(v)) - set(graph.neighbors(a.vertex))
            candidates = [(u, wu, z, wz) for u in sorted(left) for z in sorted(right)
                          for wu in books[u] for wz in books[z] if len(wu) == len(wz)
                          and u != b.query[1] and z != b.query[1]
                          and len(b.text) + len(wu) + 1 <= context_len]
            if not candidates: continue
            u, wu, z, wz = rng.choice(candidates)
            variants = [_edit(a, -1, a.vertex, w) for w in books[a.vertex]
                        if w != a.word and len(w) == len(a.word)]
            pairs.append({'donor': a, 'recipient': b, 'same_state': rng.choice(same),
                          'variant': rng.choice(variants) if variants else None,
                          'candidate_words': (wu, wz), 'candidate_vertices': (u, z)})
            used_queries.add(b.query); break
        if len(pairs) == n_pairs: break
    if not pairs: raise ValueError('No matched state pairs; increase --max-samples or test reservoir size')
    return pairs


def _patch_hook(position, value):
    def hook(module, args, output):
        result = output.clone()
        result[:, position] = value.to(device=output.device, dtype=output.dtype)
        return result
    return hook


@torch.no_grad()
def score_candidates(model, prefix, candidates, layer, patched_state, device):
    """Raw whole-codeword log scores, not a normalized next-vertex distribution."""
    seqs = [TOK.encode(prefix + word, eos=False) for word in candidates]
    width = max(map(len, seqs)) - 1
    ids = torch.full((len(seqs), width), TOK.PAD, dtype=torch.long, device=device)
    for i, seq in enumerate(seqs): ids[i, :len(seq) - 1] = torch.tensor(seq[:-1], device=device)
    position = len(TOK.encode(prefix, eos=False)) - 1
    handle = model.blocks[layer].register_forward_hook(_patch_hook(position, patched_state)) if patched_state is not None else None
    try: logits = model(ids).float().log_softmax(-1)
    finally:
        if handle is not None: handle.remove()
    return torch.stack([sum(logits[i, position + j, int(bit)] for j, bit in enumerate(word))
                        for i, word in enumerate(candidates)]).cpu()


@torch.no_grad()
def sample_next_vertex(model, prefix, language, layer, patched_state, n, seed, device, temperature):
    """Unconstrained bit sampling until the first prefix-free codeword or early EOS."""
    owners = {w: v for v, book in enumerate(language.codebooks.books) for w in book}
    prefixes = {w[:i] for w in owners for i in range(1, len(w) + 1)}
    seq = TOK.encode(prefix, eos=False); position = len(seq) - 1
    ids = torch.tensor([seq] * n, device=device); words = [''] * n
    result = [None] * n; done = [False] * n
    rng = torch.Generator(device=device).manual_seed(seed)
    handle = model.blocks[layer].register_forward_hook(_patch_hook(position, patched_state)) if patched_state is not None else None
    try:
        for _ in range(min(language.codebooks.global_code().max_len, model.cfg.context_len - len(seq))):
            logits = model(ids)[:, -1].float() / temperature
            logits[:, [TOK.PAD, TOK.BOS, TOK.SEP]] = -torch.inf
            token = torch.multinomial(logits.softmax(-1), 1, generator=rng)
            ids = torch.cat((ids, token), dim=1)
            for i, t in enumerate(token.flatten().tolist()):
                if done[i]: continue
                if t not in (0, 1): done[i] = True; continue
                words[i] += str(t)
                if words[i] in owners: result[i] = owners[words[i]]; done[i] = True
                elif words[i] not in prefixes: done[i] = True
            if all(done): break
    finally:
        if handle is not None: handle.remove()
    return result


def _summary(values, seed):
    if not values: return {'n': 0, 'mean': None, 'std': None, 'bootstrap_95_ci': None}
    rng = random.Random(seed); n = len(values)
    means = sorted(statistics.mean(rng.choices(values, k=n)) for _ in range(200))
    return {'n': n, 'mean': statistics.mean(values), 'std': statistics.stdev(values) if n > 1 else None,
            'bootstrap_95_ci': [means[4], means[194]]}


def run_analysis(model, language, source, *, caps=(200, 50, 100), n_pairs=50, seed=0,
                 batch_size=32, max_samples=20000, probe_steps=100, l2=.001,
                 rollouts=None, random_controls=3, temperature=1., device='cpu', holdout_codewords=True,
                 fit_one_codeword=False):
    if model.training: raise ValueError('Call model.eval() before frozen-model analysis')
    if min(n_pairs, batch_size, probe_steps, random_controls) < 1 or l2 < 0 or temperature <= 0:
        raise ValueError('Invalid analysis size, regularization, or temperature')
    prefix_free = language.certify().code.prefix_free
    rollouts = (4 if prefix_free else 0) if rollouts is None else rollouts
    if rollouts < 0 or (rollouts and not prefix_free):
        raise ValueError('Next-vertex rollouts require prefix-free codewords; use --rollouts 0 for suffix/UD')
    groups, sampling = collect_prefixes(source, language, caps, seed, model.cfg.context_len,
                                       max_samples, holdout_codewords, fit_one_codeword)
    states = {g: capture_states(model, [r.text for r in rows], batch_size, device) for g, rows in groups.items()}
    labels = {g: torch.tensor([r.vertex for r in rows]) for g, rows in groups.items()}
    pairs = make_pairs(groups['test'], language, n_pairs, seed, model.cfg.context_len)
    pair_states = {key: capture_states(model, [(p[key] or p['donor']).text for p in pairs], batch_size, device)
                   for key in ('donor', 'recipient', 'same_state', 'variant')}
    details = [{**{key: asdict(value) if isinstance(value, Prefix) else value for key, value in p.items()}, 'layers': []}
               for p in pairs]
    report = {'n_classes': 36, 'seed': seed, 'source': str(Path(source).resolve()), 'sampling': sampling,
              'n_pairs_requested': n_pairs, 'n_pairs_actual': len(pairs), 'layers': [],
              'rollouts_per_pair': rollouts, 'rollout_temperature': temperature,
              'codeword_variant_pairs': sum(p['variant'] is not None for p in pairs),
              'pair_coverage': {'donor_vertices': dict(Counter(p['donor'].vertex for p in pairs)),
                                'recipient_vertices': dict(Counter(p['recipient'].vertex for p in pairs))},
              'random_controls_per_layer': random_controls,
              'interpretation': 'Donor-neighbor preference shift, NOT improved recipient walk validity.',
              'scope': 'Disjoint 6x6, clean no-CoT; probes at labeled word ends. Suffix/UD boundaries may require future evidence.',
              'scoring': 'Matched equal-length two-candidate raw log-probability contrast; not normalized vertex probabilities.',
              'rollout_note': 'First-next-codeword sampling only, with BOS/PAD/SEP masked, EOS allowed; no graph constraints.',
              'bootstrap_unit': 'One paired history per semantic query; 200 bootstrap resamples; exploratory same-checkpoint intervals.'}
    artifacts = []
    baseline_scores = [score_candidates(model, p['recipient'].text, p['candidate_words'], 0, None, device) for p in pairs]
    names = ('baseline', 'full', 'vertex_subspace', 'random_subspace', 'same_state_full', 'same_state_subspace', 'donor_variant')
    for layer in range(len(model.blocks)):
        print(f'Analyzing layer {layer + 1}/{len(model.blocks)}', flush=True)
        probe = fit_probe(states['fit'][:, layer], labels['fit'], 36, probe_steps, l2)
        basis = probe_basis(probe['weight']); rank = basis.shape[1]
        generator = torch.Generator().manual_seed(seed + layer * 1009)
        random_bases = [torch.linalg.qr(torch.randn(model.cfg.d_model, rank, generator=generator), mode='reduced').Q
                        for _ in range(random_controls)]
        variant_mask = torch.tensor([r.word in sampling['heldout_codewords'].get(r.vertex, ()) for r in groups['test']])
        probe_stats = {g: evaluate_probe(probe, states[g][:, layer], labels[g]) for g in groups}
        probe_stats['heldout_codeword_test'] = evaluate_probe(probe, states['test'][variant_mask, layer], labels['test'][variant_mask])
        shuffled = labels['fit'][torch.randperm(len(labels['fit']), generator=generator)]
        control = fit_probe(states['fit'][:, layer], shuffled, 36, probe_steps, l2)
        probe_stats['shuffled_label_test'] = evaluate_probe(control, states['test'][:, layer], labels['test'])
        measures = {name: [] for name in names}
        for index, p in enumerate(pairs):
            a = pair_states['donor'][index, layer]; b = pair_states['recipient'][index, layer]
            same = pair_states['same_state'][index, layer]
            conditions = {'baseline': [None], 'full': [a], 'vertex_subspace': [interchange(b, a, basis)],
                          'random_subspace': [interchange(b, a, q) for q in random_bases],
                          'same_state_full': [same], 'same_state_subspace': [interchange(b, same, basis)],
                          'donor_variant': [interchange(b, pair_states['variant'][index, layer], basis)] if p['variant'] else []}
            base_margin = float(baseline_scores[index][0] - baseline_scores[index][1]); pair_result = {}
            for name, patches in conditions.items():
                outcomes = []
                for patch in patches:
                    scores = baseline_scores[index] if patch is None else score_candidates(model, p['recipient'].text, p['candidate_words'], layer, patch, device)
                    margin = float(scores[0] - scores[1])
                    item = {'candidate_logprob_margin': margin, 'delta_logprob_margin': margin - base_margin,
                            'patch_l2': float(torch.linalg.vector_norm(patch - b)) if patch is not None else 0.}
                    if rollouts:
                        vertices = sample_next_vertex(model, p['recipient'].text, language, layer, patch,
                                                      rollouts, seed + index * 10007, device, temperature)
                        donor_nb = set(language.graph.neighbors(p['donor'].vertex))
                        recipient_nb = set(language.graph.neighbors(p['recipient'].vertex))
                        item.update(first_vertex_decodable_pct=100 * sum(v is not None for v in vertices) / rollouts,
                                    donor_only_neighbor_pct=100 * sum(v in donor_nb - recipient_nb for v in vertices) / rollouts,
                                    recipient_only_neighbor_pct=100 * sum(v in recipient_nb - donor_nb for v in vertices) / rollouts,
                                    recipient_valid_step_pct=100 * sum(v in recipient_nb for v in vertices) / rollouts,
                                    sampled_vertices=vertices)
                    outcomes.append(item)
                if outcomes:
                    average = {metric: statistics.mean(o[metric] for o in outcomes) for metric in outcomes[0] if metric != 'sampled_vertices'}
                    measures[name].append(average); pair_result[name] = {'mean': average, 'replicates': outcomes}
            details[index]['layers'].append({'layer': layer + 1, 'conditions': pair_result})
        interchange_stats = {name: {metric: _summary([m[metric] for m in values], seed + layer)
                                   for metric in values[0]} if values else {'n': 0}
                             for name, values in measures.items()}
        report['layers'].append({'layer': layer + 1, 'probe': probe_stats, 'subspace_rank': rank,
                                 'interchange': interchange_stats})
        artifacts.append({'layer': layer + 1, **probe, 'basis': basis, 'random_bases': random_bases})
    return report, details, artifacts


def save_analysis(out_dir, report, details, probes):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    if (out / 'vertex_analysis.json').exists(): raise ValueError('Choose a new output directory; report already exists')
    (out / 'vertex_analysis.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out / 'interchange_pairs.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in details), encoding='utf-8')
    torch.save(probes, out / 'vertex_probes.pt')
    lines = ['# Layer-wise vertex probing and state interchange', '',
             'Frozen model; 36 classes. Layers are one-based block outputs at the last bit of a labeled codeword.', '',
             f"Matched test queries: {report['n_pairs_actual']}/{report['n_pairs_requested']} requested; "
             f"equal-length donor-codeword variants: {report['codeword_variant_pairs']}.", '',
             'A positive intervention effect shifts preference toward donor-only neighbors. It is **not** an improvement in recipient walk validity.', '',
             '## Vertex probes', '',
             '| Layer | Fit accuracy | Dev accuracy | Test accuracy | Held-out codeword accuracy (n) | Rank |',
             '|---|---|---|---|---|---|']
    def number(value): return 'n/a' if value is None else f'{value:.3f}'
    for row in report['layers']:
        p = row['probe']; v = p['heldout_codeword_test']
        lines.append(f"| {row['layer']} | {number(p['fit']['accuracy_pct'])} | {number(p['dev']['accuracy_pct'])} | "
                     f"{number(p['test']['accuracy_pct'])} | {number(v['accuracy_pct'])} ({v['n']}) | {row['subspace_rank']} |")
    lines += ['', '## Interchange effects', '',
              'Raw, equal-length two-candidate log-probability contrast. Bootstrap intervals resample the held-out query pairs, not model seeds.', '',
              '| Layer | Condition | Pairs | Mean change | Bootstrap 95% interval |', '|---|---|---|---|---|']
    for row in report['layers']:
        for name, values in row['interchange'].items():
            metric = values.get('delta_logprob_margin', {})
            ci = metric.get('bootstrap_95_ci')
            interval = 'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'
            lines.append(f"| {row['layer']} | {name} | {metric.get('n', 0)} | {number(metric.get('mean'))} | {interval} |")
    lines += ['', '## Interpretation limits', '',
              '- Probe fitting/dev/test use disjoint semantic-query groups within the selected source split.',
              ('- Only the first listed codeword per vertex is allowed in fit/dev endpoint labels; all other forms are held out.'
               if report['sampling']['fit_one_codeword'] else
               '- One word per multi-word vertex is excluded from fit/dev endpoint labels.'),
              '- Held-out endpoint forms are not unseen to the original model and may appear earlier in probe fitting histories.',
              '- Probe directions are candidate subspaces, not a proof of disentangled vertex features.',
              '- Same-state controls use a different valid history; donor-variant controls are omitted where no equal-length alternative exists.',
              '- Suffix/UD probes use reference boundaries; the current state may not be identifiable without future bits.',
              '- Sampled next-vertex rates, when enabled, are not complete-answer semantic-success rates.',
              '- Matching and coverage restrictions must be considered before generalizing to all queries.', '']
    (out / 'vertex_analysis.md').write_text('\n'.join(lines), encoding='utf-8')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 4), layout='constrained'); FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2); layers = [r['layer'] for r in report['layers']]
    for key in ('test', 'heldout_codeword_test', 'shuffled_label_test'):
        axes[0].plot(layers, [r['probe'][key]['accuracy_pct'] for r in report['layers']], marker='o', label=key)
    axes[0].axhline(100 / 36, linestyle=':', color='gray', label='36-class chance')
    axes[0].set(xlabel='Layer (after complete block)', ylabel='Probe accuracy (%)'); axes[0].legend()
    for key in ('full', 'vertex_subspace', 'random_subspace', 'same_state_full', 'same_state_subspace', 'donor_variant'):
        axes[1].plot(layers, [r['interchange'][key].get('delta_logprob_margin', {}).get('mean') for r in report['layers']], marker='o', label=key)
    axes[1].axhline(0, color='gray', linestyle=':')
    axes[1].set(xlabel='Layer', ylabel='Change in donor-only vs recipient-only log score'); axes[1].legend(fontsize=8)
    fig.savefig(out / 'layer_summary.png', dpi=160)
    for row in report['layers']:
        fig = Figure(figsize=(8, 7), layout='constrained'); FigureCanvasAgg(fig); ax = fig.subplots()
        matrix = torch.tensor(row['probe']['test']['confusion']).float()
        normalized = matrix / matrix.sum(1, keepdim=True).clamp_min(1)
        im = ax.imshow(normalized.numpy(), vmin=0, vmax=1, cmap='Blues')
        ax.set(title=f"Layer {row['layer']} held-out vertex probe", xlabel='Predicted vertex', ylabel='True vertex')
        fig.colorbar(im, ax=ax, label='Within-vertex proportion')
        fig.savefig(out / f"confusion_layer_{row['layer']:02}.png", dpi=140)
    return out / 'vertex_analysis.json'
