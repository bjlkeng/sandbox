import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from PIL import Image
from recordings import save_recording
from recordings.gallery import write_gallery
from test_recordings_overlays import synthetic


class RecordingCLITests(unittest.TestCase):
    def command(self,*args):
        return subprocess.run([sys.executable,'-m','recordings',*map(str,args)],
            env=os.environ|{'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)

    def test_data_only_cli_exports_exact_timing_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'record.json';save_recording(synthetic('a',0),source)
            for name in ('a','b'):
                output=root/name/'episode.gif'
                result=self.command('episode',source,'--output',output,'--stride',2,'--width',320,'--height',240,'--hold-ms',200)
                self.assertEqual(result.returncode,0,result.stderr)
            a=root/'a/episode.gif';b=root/'b/episode.gif'
            self.assertEqual(a.read_bytes(),b.read_bytes())
            sidecar=json.loads(a.with_suffix('.gif.json').read_text())
            self.assertEqual(sidecar['selected_steps'],[0,2,4,5])
            self.assertEqual(sidecar['encoded_duration_ms'],300)
            before=a.read_bytes();result=self.command('episode',source,'--output',a)
            self.assertEqual(result.returncode,2);self.assertEqual(a.read_bytes(),before)
            bad=self.command('episode',source,'--output',root/'bad.gif','--speed',100)
            self.assertEqual(bad.returncode,2);self.assertFalse((root/'bad.gif').exists())

    def test_cli_rejects_misaligned_checkpoint_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);paths=[]
            for method,stage in [('a',0),('a',100),('b',0)]:
                path=root/f'{method}{stage}.json';save_recording(synthetic(method,stage),path);paths.append(path)
            output=root/'bad.gif';result=self.command('progress',*paths,'--output',output)
            self.assertEqual(result.returncode,2);self.assertIn('match stages',result.stderr)
            self.assertFalse(output.exists())

    def test_gallery_inlines_media_and_escapes_untrusted_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);gif=root/'a.gif';Image.new('RGB',(4,4),'red').save(gif)
            entry=dict(environment='test',clock='Episode time',method='a',stage='0',title='test',note='test',
                       settings={'label':'</script><script>bad()</script>'},path=gif)
            page=root/'gallery.html';write_gallery([entry],page);html=page.read_text()
            self.assertIn('data:image/gif;base64,',html)
            self.assertNotIn('</script><script>bad()',html)
            self.assertNotIn('fetch(',html)
            with self.assertRaises(FileExistsError):write_gallery([entry],page)


if __name__=='__main__':unittest.main()
