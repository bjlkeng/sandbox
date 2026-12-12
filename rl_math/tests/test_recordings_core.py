from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from recordings import EpisodeRecord, Recording, export_gif, load_recording, save_recording
from recordings.core import record_bytes


def fixture():
    episode = EpisodeRecord(seed=13, states=tuple({'x':i} for i in range(6)),
        actions=(0,1,0,1,0), rewards=(1.,2.,-3.,4.,5.), terminated=True,
        truncated=False, outcome='goal')
    metadata = dict(environment='test', environment_settings={}, algorithm='fixed',
        algorithm_settings={}, snapshot_kind='frozen_policy', train_interactions=None,
        training_seed=None, checkpoint=None, label='Frozen fixture, no training',
        selection='Only declared fixture', timestep_seconds=.02,
        evaluation={'mode':'stochastic','cap':None,'action_seed':None}, versions={})
    return Recording(metadata, (episode,))


class RecordingTests(unittest.TestCase):
    def test_json_round_trip_keeps_rewards_boundaries_and_source(self):
        record=fixture()
        with tempfile.TemporaryDirectory() as root:
            p=save_recording(record,Path(root)/'record.json')
            restored=load_recording(p)
            self.assertEqual(restored,record)
            self.assertEqual(restored.episodes[0].return_,9)
            self.assertEqual(record_bytes(restored),p.read_bytes())
            with self.assertRaises(FileExistsError):save_recording(record,p)

    def test_bad_episode_and_invented_history_are_rejected(self):
        r=fixture();e=r.episodes[0]
        bad=[replace(r,episodes=(replace(e,states=e.states[:-1]),)),
             replace(r,episodes=(replace(e,terminated=False),)),
             replace(r,episodes=(replace(e,rewards=(float('nan'),)*5),)),
             replace(r,episodes=(replace(e,seed=True),)),
             replace(r,metadata=r.metadata|{'train_interactions':100}),
             replace(r,metadata=r.metadata|{'snapshot_kind':'checkpoint'}),
             replace(r,episodes=(e,e)),
             replace(r,overlays={'hidden':float('inf')})]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):record_bytes(record)

    def test_gif_keeps_short_final_stride_time_and_real_final_state(self):
        record=fixture();seen=[]
        def render(r,episode,index,size):
            seen.append(index)
            return Image.new('RGB',size,(r.episodes[episode].states[index]['x']*40,40,200))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'clip.gif'
            metadata=export_gif(record,render,path,width=80,height=60,stride=2,hold_ms=200)
            self.assertEqual(seen,[0,2,4,5])
            self.assertEqual(metadata['frame_durations_ms'],[40,40,20,200])
            self.assertEqual(metadata['encoded_duration_ms'],300)
            self.assertEqual(metadata['episode_steps'],5)
            with Image.open(path) as gif:
                self.assertEqual(gif.size,(80,60));self.assertEqual(gif.n_frames,4)
                gif.seek(3)
                self.assertEqual(gif.convert('RGB').getpixel((0,0)),(200,40,200))
            before=path.read_bytes()
            with self.assertRaises(FileExistsError):export_gif(record,render,path)
            self.assertEqual(path.read_bytes(),before)

    def test_replay_is_deterministic_and_identical_frames_keep_time(self):
        def render(r,e,i,size):return Image.new('RGB',size,'blue')
        with tempfile.TemporaryDirectory() as root:
            a=Path(root)/'a/clip.gif';b=Path(root)/'b/clip.gif'
            x=export_gif(fixture(),render,a,width=32,height=24,stride=2,hold_ms=200)
            export_gif(fixture(),render,b,width=32,height=24,stride=2,hold_ms=200)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            self.assertEqual(a.with_suffix('.gif.json').read_bytes(),b.with_suffix('.gif.json').read_bytes())
            self.assertLessEqual(x['encoded_frames'],x['selected_frames'])
            self.assertEqual(x['encoded_duration_ms'],300)

    def test_unrepresentable_timing_and_invalid_renderer_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'clip.gif'
            with self.assertRaises(ValueError):
                export_gif(fixture(),lambda *a:None,p,stride=1,speed=3)
            with self.assertRaises(ValueError):
                export_gif(fixture(),lambda *a:Image.new('RGB',(1,1)),p)
            self.assertFalse(p.exists())


if __name__=='__main__':unittest.main()
