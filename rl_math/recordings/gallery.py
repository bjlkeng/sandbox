"""Offline single-active-GIF gallery, with complete settings beside each clip."""
import base64
import json
from pathlib import Path


def write_gallery(entries,path):
    """Entries carry environment/method/stage/clock/title/path/settings."""
    clips=[]
    for entry in sorted(entries,key=lambda e: 0 if e['environment']=='CartPole-v1' and e['clock']=='Training interactions' else 1):
        clip={k:v for k,v in entry.items() if k!='path'}
        clip['src']='data:image/gif;base64,'+base64.b64encode(Path(entry['path']).read_bytes()).decode()
        clips.append(clip)
    payload=json.dumps(clips,allow_nan=False).replace('<','\\u003c')
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{font-family:var(--font-sans,system-ui);color:var(--foreground,#18212d)}
body{margin:0}p{line-height:1.5} .controls{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}label{display:grid;gap:5px;flex:1;min-width:130px;font-size:13px}
select{min-width:0;width:100%;box-sizing:border-box}select,button{font:inherit;padding:8px;border:1px solid var(--border,#cbd5e1);border-radius:var(--radius,6px);background:var(--card,#fff);color:inherit;max-width:100%}
img{display:block;width:100%;height:auto;background:white;border-radius:var(--radius,6px)}
.card{padding:16px;border-radius:var(--radius,8px);background:var(--card,#f1f5f9);margin-top:14px}h3{margin:0 0 8px;font-size:16px}pre{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}#note{font-size:13px;color:var(--muted-foreground,#526073)}
</style>
<p>Watch saved policies change across real training checkpoints, or replay one episode. Fixed seed selection retains failures. The distributions use two predetermined examples per checkpoint; they are not the original multi-seed learning curves.</p>
<div class="controls"><label>Environment<select id="environment"></select></label><label>View<select id="clock"></select></label><label>Algorithm<select id="method"></select></label><label>Snapshot<select id="stage"></select></label></div>
<h3 id="title"></h3><img id="movie" alt="Selected saved evaluation animation"><p id="note"></p><button id="restart" type="button">Restart animation</button>
<div class="card"><details><summary>Setup, selection and provenance</summary><pre id="settings"></pre></details></div>
<script>
const clips=PAYLOAD;
const ids=['environment','clock','method','stage'];const ui=Object.fromEntries(ids.map(x=>[x,document.getElementById(x)]));
function populate(id,rows){const old=ui[id].value;ui[id].replaceChildren(...[...new Set(rows.map(x=>String(x[id])))].map(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;return o}));if([...ui[id].options].some(o=>o.value===old))ui[id].value=old;}
function update(start=0){let rows=clips;ids.forEach((id,i)=>{if(i>=start)populate(id,rows);rows=rows.filter(x=>String(x[id])===ui[id].value)});const clip=rows[0];document.getElementById('movie').src=clip.src;document.getElementById('title').textContent=clip.title;document.getElementById('settings').textContent=JSON.stringify(clip.settings,null,2);document.getElementById('note').textContent=clip.note;}
ids.forEach((id,i)=>ui[id].addEventListener('change',()=>update(i+1)));document.getElementById('restart').onclick=()=>{const m=document.getElementById('movie');const src=m.src;m.removeAttribute('src');requestAnimationFrame(()=>m.src=src)};update();
</script>'''.replace('PAYLOAD',payload)
    with Path(path).open('x') as stream:stream.write(html)
