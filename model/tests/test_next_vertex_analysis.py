import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from config import ModelConfig
from model import Model
from test_vertex_analysis import fixture
from next_vertex_analysis import aggregate_words, reweight_final, run_next_analysis, readout
from vertex_analysis import score_candidates, capture_states


class NextVertexAnalysisTests(unittest.TestCase):
    def test_direct_output_control_steers_both_bits_at_equal_patch_norm(self):
        model = Model(ModelConfig(d_model=8, n_layers=2, n_heads=2, vocab_size=6, context_len=32)).eval()
        q = ((model.lm_head.weight[1]-model.lm_head.weight[0])*model.norm.weight).detach()
        q = q/q.norm()
        for target in (0, 1):
            direction = q if target == 1 else -q
            h = -direction
            before = readout(model, h, 'cpu')
            after = readout(model, h+2*direction, 'cpu')
            self.assertGreater(float(before[1-target]),float(before[target]))
            self.assertGreater(float(after[target]),float(after[1-target]))

    def test_all_forms_are_summed_and_final_patch_reweights_first_bit_only(self):
        masses = aggregate_words(torch.tensor([.1, .2, .3]).log(), [0, 0, 1], [0, 1, 1])
        self.assertTrue(torch.allclose(masses.exp().sum(1)[:2], torch.tensor([.3, .3])))
        updated = reweight_final(masses, torch.tensor([.5, .5]).log(), torch.tensor([.25, .75]).log())
        self.assertTrue(torch.allclose(updated.exp()[:2], torch.tensor([.35, .45])))

    def test_analytic_final_patch_matches_actual_whole_codeword_scores(self):
        torch.manual_seed(4)
        model = Model(ModelConfig(d_model=8, n_layers=2, n_heads=2, vocab_size=6, context_len=32)).eval()
        words = ['000', '010', '100', '110']; owners = [0, 0, 1, 1]
        prefix = '01'; h = capture_states(model, [prefix], 1, 'cpu')[0, -1] + .5
        from vertex_analysis import TOK
        ids = torch.tensor([TOK.encode(prefix, eos=False)])
        with torch.no_grad():
            base = model(ids)[0, -1].log_softmax(-1)
            patched = model.lm_head(model.norm(h)).log_softmax(-1)
        before = aggregate_words(score_candidates(model, prefix, words, 1, None, 'cpu'), owners, [int(w[0]) for w in words])
        actual = aggregate_words(score_candidates(model, prefix, words, 1, h, 'cpu'), owners, [int(w[0]) for w in words]).logsumexp(1)
        self.assertTrue(torch.allclose(reweight_final(before, base[:2], patched[:2])[:2], actual[:2], atol=1e-5))

    def test_small_analysis_saves_probe_and_both_direction_reports_without_weight_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.jsonl'; language = fixture(path)
            model = Model(ModelConfig(d_model=8, n_layers=2, n_heads=2, vocab_size=6, context_len=256)).eval()
            before = {k: v.clone() for k, v in model.state_dict().items()}
            out = Path(temp) / 'out'
            report = run_next_analysis(model, language, path, out, caps=(2, 1, 1),
                max_samples=400, batch_size=16, probe_steps=2, pairs=2, alphas=(0., .1))
            self.assertEqual(len(report['layers']), 2)
            self.assertEqual(set(report['steering']), {'0_to_1', '1_to_0'})
            self.assertTrue((out / 'next_vertex_analysis.json').is_file())
            self.assertTrue((out / 'next_vertex_probes.pt').is_file())
            self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))
            self.assertTrue(all(not b._forward_hooks for b in model.blocks))


if __name__ == '__main__': unittest.main()
