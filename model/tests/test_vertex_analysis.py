import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import importlib.util
import contextlib
import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import _paths
from config import ModelConfig
from model import Model
from synthdata.codebooks import Codebooks
from synthdata.graphs import make_grid
from synthdata.language import Language
from synthdata.qa import LatentQASample, encode_qa
from synthdata.config import TaskConfig
from vertex_analysis import (collect_prefixes, capture_states, fit_probe, probe_basis,
                             interchange, make_pairs, score_candidates, run_analysis)


def fixture(path):
    language = Language(make_grid(6), Codebooks(tuple(
        tuple(format(2 * v + i, '07b') for i in range(2)) for v in range(36))))
    rng = random.Random(3)
    samples = []
    for _ in range(400):
        walk = [rng.randrange(36)]
        for _ in range(10): walk.append(rng.choice(language.graph.neighbors(walk[-1])))
        samples.append(encode_qa(LatentQASample((walk[0], walk[-1]), tuple(walk), (len(walk),)),
                                 language, TaskConfig(type='path-qa', allow_repeats=True), rng))
    path.write_text(''.join(json.dumps(s.to_dict()) + '\n' for s in samples))
    return language


class VertexAnalysisTests(unittest.TestCase):
    def test_one_fit_codeword_holds_out_every_other_form(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.jsonl'; language = fixture(path)
            books = list(language.codebooks.books)
            books[0] = books[0] + ('1111111',)
            language = Language(language.graph, Codebooks(tuple(books)))
            groups, info = collect_prefixes(path, language, (4, 2, 3), 0, 256, 400,
                                           fit_one_codeword=True)
            for row in groups['fit'] + groups['dev']:
                self.assertEqual(row.word, language.codebooks[row.vertex][0])
            self.assertEqual(info['heldout_codewords'][0], list(books[0][1:]))
            self.assertTrue(any(row.word in info['heldout_codewords'][row.vertex]
                                for row in groups['test']))

    def test_subspace_exchange_preserves_orthogonal_component(self):
        a = torch.tensor([[1., 2., 3.]])
        b = torch.tensor([[7., 8., 9.]])
        q = torch.tensor([[1.], [0.], [0.]])
        self.assertTrue(torch.equal(interchange(a, b, q), torch.tensor([[7., 2., 3.]])))
        w = torch.tensor([[2., 1., 0.], [0., 1., 0.]])
        basis = probe_basis(w)
        self.assertEqual(basis.shape, (3, 1))
        self.assertTrue(torch.allclose(basis.T @ basis, torch.eye(1)))
        self.assertTrue(torch.allclose(basis @ basis.T, probe_basis(w + 5) @ probe_basis(w + 5).T))

    def test_queries_are_grouped_and_heldout_codewords_not_used_for_fitting(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.jsonl'; language = fixture(path)
            groups, info = collect_prefixes(path, language, (4, 2, 3), 0, 256, 400)
            queries = [{r.query for r in group} for group in groups.values()]
            self.assertTrue(all(not queries[i] & queries[j] for i in range(3) for j in range(i)))
            self.assertEqual({r.vertex for r in groups['fit']}, set(range(36)))
            for r in groups['fit'] + groups['dev']: self.assertNotEqual(r.word, language.codebooks[r.vertex][-1])
            self.assertTrue(any(r.word == language.codebooks[r.vertex][-1] for r in groups['test']))
            pairs = make_pairs(groups['test'], language, 3, 0, 256)
            self.assertEqual(len(pairs), 3)
            for pair in pairs:
                a, b, same = (pair[k] for k in ('donor', 'recipient', 'same_state'))
                self.assertEqual(a.query, b.query)
                self.assertEqual(len(a.text), len(b.text))
                self.assertEqual(len(same.text), len(b.text))
                self.assertEqual(same.vertex, b.vertex)
                self.assertNotEqual(same.walk, b.walk)
                for r in (a, b, same):
                    self.assertTrue(all(language.graph.is_edge(u, v) for u, v in zip(r.walk, r.walk[1:])))

    def test_hooks_capture_each_layer_and_do_not_change_or_leak_future(self):
        torch.manual_seed(1)
        model = Model(ModelConfig(d_model=8, n_layers=2, n_heads=2, context_len=32, vocab_size=6)).eval()
        original = model(torch.tensor([[2, 0, 1]])).detach()
        states = capture_states(model, ['01', '0111'], 2, 'cpu')
        self.assertEqual(states.shape, (2, 2, 8))
        # Same position inside two different future continuations must be unchanged.
        seen = []
        handle = model.blocks[0].register_forward_hook(lambda m, a, out: seen.append(out[:, 2].detach().clone()))
        model(torch.tensor([[2, 0, 1, 0]])); model(torch.tensor([[2, 0, 1, 1]])); handle.remove()
        self.assertTrue(torch.allclose(seen[0], seen[1]))
        self.assertTrue(torch.equal(original, model(torch.tensor([[2, 0, 1]])).detach()))
        before = [len(b._forward_hooks) for b in model.blocks]
        baseline = score_candidates(model, '01', ['00', '11'], 0, None, 'cpu')
        donor = states[0, 0]
        patched = score_candidates(model, '01', ['00', '11'], 0, donor, 'cpu')
        self.assertTrue(torch.allclose(baseline, patched, atol=1e-6))
        self.assertEqual(before, [len(b._forward_hooks) for b in model.blocks])
        log_probs = model(torch.tensor([[2, 0, 1, 0]])).log_softmax(-1)
        expected = log_probs[0, 2, 0] + log_probs[0, 3, 0]
        self.assertTrue(torch.allclose(baseline[0], expected, atol=1e-6))
        changed = score_candidates(model, '01', ['00', '11'], 0, donor + 2, 'cpu')
        self.assertFalse(torch.allclose(baseline, changed))
        self.assertEqual(before, [len(b._forward_hooks) for b in model.blocks])

    def test_probe_learns_36_classes_and_returns_raw_space_weights(self):
        x = torch.eye(36).repeat(3, 1); y = torch.arange(36).repeat(3)
        probe = fit_probe(x, y, 36, 50, .0001)
        self.assertTrue(torch.equal((x @ probe['weight'].T + probe['bias']).argmax(1), y))
        self.assertLessEqual(probe_basis(probe['weight']).shape[1], 35)

    def test_end_to_end_reports_all_layers_controls_and_keeps_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.jsonl'; language = fixture(path)
            torch.manual_seed(7)
            model = Model(ModelConfig(d_model=8, n_layers=2, n_heads=2, context_len=256, vocab_size=6)).eval()
            before = {k: v.clone() for k, v in model.state_dict().items()}
            report, details, probes = run_analysis(model, language, path, caps=(3, 2, 2),
                n_pairs=2, probe_steps=3, batch_size=32, max_samples=400, rollouts=1, random_controls=1)
            self.assertEqual(len(report['layers']), 2)
            self.assertEqual(report['n_classes'], 36)
            self.assertEqual(len(details), 2)
            for layer in report['layers']:
                self.assertEqual(len(layer['probe']['test']['confusion']), 36)
                self.assertEqual(set(layer['interchange']), {'baseline', 'full', 'vertex_subspace',
                    'random_subspace', 'same_state_full', 'same_state_subspace', 'donor_variant'})
            self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))
            self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_cli_creates_reports_plots_and_rejects_overwrite(self):
        spec = importlib.util.spec_from_file_location('vertex_cli', Path(__file__).resolve().parents[1] / 'scripts/analyze_vertices.py')
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'test.jsonl'; language = fixture(path)
            (root / 'codebook.json').write_text(json.dumps({'graph': language.graph.to_dict(),
                'codebooks': language.codebooks.to_dict(), 'walk_len': [2, 14]}))
            (root / 'manifest.json').write_text(json.dumps({'config': {'task': {'type': 'path-qa', 'cot_mode': 'none'}}}))
            cfg = ModelConfig(d_model=8, n_layers=2, n_heads=2, vocab_size=6, context_len=256)
            model = Model(cfg); ckpt = root / 'best.pt'
            torch.save({'model': model.state_dict(), 'config': {'model': cfg.to_dict()}}, ckpt)
            args = [str(ckpt), '--dataset', str(root), '--device', 'cpu', '--fit-per-vertex', '3',
                '--dev-per-vertex', '2', '--test-per-vertex', '2', '--max-samples', '400',
                '--pairs', '2', '--probe-steps', '2', '--rollouts', '0', '--random-controls', '1',
                '--fit-one-codeword', '--out-dir', str(root / 'analysis')]
            self.assertEqual(cli.main(args), 0)
            out = root / 'analysis'
            for name in ('vertex_analysis.json', 'vertex_analysis.md', 'interchange_pairs.jsonl',
                         'vertex_probes.pt', 'layer_summary.png', 'confusion_layer_01.png', 'confusion_layer_02.png'):
                self.assertTrue((out / name).is_file(), name)
            report = json.loads((out / 'vertex_analysis.json').read_text())
            self.assertEqual(len(report['layers']), 2)
            self.assertTrue(report['sampling']['fit_one_codeword'])
            self.assertTrue(all(len(words) == 1 for words in report['sampling']['fit_codewords'].values()))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit): cli.main(args)


if __name__ == '__main__': unittest.main()
