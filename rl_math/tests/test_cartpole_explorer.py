from html.parser import HTMLParser
import base64
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from cartpole.evaluation import evaluate
from cartpole.explorer import page_data, trace_actor, write_page
from common.networks import CategoricalMLPPolicy


class EmbeddedData(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.data = ''

    def handle_starttag(self, tag, attrs):
        self.active = tag == 'script' and dict(attrs).get('id') == 'trajectory-data'

    def handle_data(self, value):
        if self.active:
            self.data += value

    def handle_endtag(self, tag):
        if tag == 'script':
            self.active = False


class ExplorerTests(unittest.TestCase):
    def test_trajectories_retain_states_actions_and_evaluation_rng(self):
        torch.manual_seed(23)
        actor = CategoricalMLPPolicy(4, 2, device='cpu')
        seeds = [2000000000, 2000000001]
        traces = trace_actor(actor, seeds, action_seed=91)
        expected = evaluate(actor, seeds, action_seed=91)
        self.assertEqual([t['return_'] for t in traces], expected['returns'])
        self.assertEqual([t['length'] for t in traces], expected['lengths'])
        for trace in traces:
            self.assertEqual(len(trace['states']), len(trace['actions'])+1)
            self.assertTrue(trace['terminated'] or trace['truncated'])
            self.assertTrue(np.isfinite(trace['states']).all())
            self.assertTrue(set(trace['actions']) <= {0, 1})

    def test_self_contained_page_preserves_raw_and_compacts_only_drawing(self):
        raw = {'seeds': [0], 'methods': {'td': {'label': 'TD', 'color': '#cc6677'}},
               'traces': {'td': {'0': {'final': [{'states': [[.123456789, 8., -.234567891, 9.]],
                                                   'actions': [], 'length': 0}]}}}}
        compact = page_data(raw)
        self.assertEqual(compact['traces']['td']['0']['final'][0]['states'], [[.123457, -.234568]])
        self.assertEqual(raw['traces']['td']['0']['final'][0]['states'][0][1], 8.)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('learning.png', 'seeds.png'):
                Image.new('RGB', (2, 2), 'white').save(root/name)
            page = write_page(raw, root/'output', root)
            html = page.read_text()
            parser = EmbeddedData()
            parser.feed(html)
            self.assertEqual(json.loads(gzip.decompress(base64.b64decode(parser.data))), compact)
            self.assertEqual(json.loads((page.parent/'trajectories.json').read_text()), raw)
            self.assertEqual(html.count('data:image/png;base64,'), 2)
            self.assertNotIn('__TRAJECTORIES__', html)
            self.assertNotIn('fetch(', html)
            with self.assertRaises(FileExistsError):
                write_page(raw, root/'output', root)


if __name__ == '__main__':
    unittest.main()
