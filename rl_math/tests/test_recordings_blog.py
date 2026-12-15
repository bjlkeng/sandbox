from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from recordings.blog import four_stages, learning_curves, episode_view, write_figure
from test_recordings_overlays import synthetic


def run(seed,values):
    return dict(config=dict(seed=seed),evaluations=[dict(train_interactions=t,seeds=[10+seed,20+seed],
        mode='stochastic',cap=500,returns=v) for t,v in zip([0,100],values)])


class BlogFigureTests(unittest.TestCase):
    def test_four_stages_are_genuine_spaced_and_include_endpoints(self):
        self.assertEqual(four_stages(list(range(0,30001,5000))),[0,10000,20000,30000])
        self.assertEqual(four_stages(list(range(0,1024001,102400))),[0,307200,716800,1024000])
        for bad in ([0,1,2],[0,1,1,3],[1,0,2,3]):
            with self.assertRaises(ValueError):four_stages(bad)

    def test_curve_aggregates_seed_means_with_sample_sd(self):
        a=run(0,[[0,2],[2,4]]);b=run(1,[[2,4],[6,8]])
        curve=learning_curves([a,b],[0,100])
        np.testing.assert_allclose(curve['mean'],[2,5])
        np.testing.assert_allclose(curve['sd'],[np.sqrt(2),np.sqrt(8)])
        self.assertEqual(curve['seed_means'],[[1,3],[3,7]])
        self.assertEqual(curve['evaluation_episodes'],2)
        missing=deepcopy(b);missing['evaluations'].pop()
        with self.assertRaises(ValueError):learning_curves([a,missing],[0,100])
        with self.assertRaises(ValueError):learning_curves([a,a],[0,100])

    def test_endings_distinguish_cap_failure_and_early_success(self):
        record=synthetic('ppo',0);e=record.episodes[0]
        record=replace(record,metadata=record.metadata|{'evaluation':dict(mode='stochastic',cap=e.length,action_seed=1)})
        good=replace(record,episodes=(replace(e,terminated=False,truncated=True,outcome='timeout'),))
        self.assertTrue(episode_view(good,0)['success'])
        # Physical termination wins, even if a simultaneous cap was reached.
        bad=replace(record,episodes=(replace(e,terminated=True,truncated=True),))
        self.assertFalse(episode_view(bad,0)['success']);self.assertIn('FAILED',episode_view(bad,0)['ending'])
        lunar=replace(record,metadata=record.metadata|{'environment':'LunarLander-v3','evaluation':dict(mode='stochastic',cap=1000,action_seed=1)},
            episodes=(replace(e,outcome='landed',states=tuple(dict(poses=[0.]*9) for _ in e.states),
                render_data=dict(vertices=[],terrain=[],pad=[],cumulative_rewards=[0.]*(e.length+1))),))
        self.assertTrue(episode_view(lunar,0)['success'])
        self.assertFalse(episode_view(replace(lunar,episodes=(replace(lunar.episodes[0],outcome='crash'),)),0)['success'])
        self.assertIn('NOT LANDED',episode_view(replace(lunar,episodes=(replace(lunar.episodes[0],outcome='timeout'),)),0)['ending'])

    def test_html_has_no_external_assets_and_escapes_script_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'figure.html'
            data=dict(environment='CartPole-v1',label='</script><script>bad()</script>')
            write_figure(data,path);html=path.read_text()
            self.assertNotIn('</script><script>bad()',html)
            self.assertNotIn('src="http',html)
            payload=html.split('<script id="study-data" type="application/json">')[1].split('</script>')[0]
            self.assertEqual(json.loads(payload),data)
            with self.assertRaises(FileExistsError):write_figure(data,path)


if __name__=='__main__':unittest.main()
