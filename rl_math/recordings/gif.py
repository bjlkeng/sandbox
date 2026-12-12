"""Deterministic RGB GIF export through an environment-provided renderer."""
from io import BytesIO
from importlib.metadata import version
import platform
import hashlib
import json
import math
from pathlib import Path
from PIL import Image
from recordings.core import record_digest


def _duration(milliseconds):
    if not math.isfinite(milliseconds) or milliseconds < 10 or milliseconds > 655350:
        raise ValueError('GIF frame timing must lie between 10 and 655350 ms; adjust speed/stride')
    return int(math.floor(milliseconds / 10 + .5)) * 10


def export_gif(record, renderer, path, *, episode=0, width=480, height=320,
               stride=4, speed=1., hold_ms=400):
    """renderer(record, episode_index, state_index, size) -> RGB/RGBA PIL image.

    Include the initial and actual final state. Durations follow observed episode
    time, including a shorter last stride, then an explicit final-frame hold.
    GIF delays are rounded to 10ms; timing below that resolution is rejected.
    Pillow may coalesce identical images: report selected AND encoded counts.
    """
    record.validate()
    for value in (width, height, stride):
        if type(value) is not int or value < 1:
            raise ValueError('positive integer dimensions/stride required')
    if type(episode) is not int or not 0 <= episode < len(record.episodes):
        raise ValueError('episode index out of range')
    if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('positive finite speed required')
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + '.json')
    if path.exists() or sidecar.exists():
        raise FileExistsError('choose new GIF and sidecar paths')
    e = record.episodes[episode]
    indices = list(range(0, e.length, stride)) + [e.length]
    dt = record.metadata['timestep_seconds']
    durations = [_duration((b-a)*dt*1000/speed) for a,b in zip(indices,indices[1:])]
    durations.append(_duration(hold_ms))
    frames = []
    for index in indices:
        frame = renderer(record, episode, index, (width, height))
        if not isinstance(frame, Image.Image) or frame.size != (width, height):
            raise ValueError('renderer must return a PIL image of the requested dimensions')
        frames.append(frame.convert('RGB'))
    manifest = dict(clock='episode', recording_sha256=record_digest(record),
        episode=episode, evaluation_seed=e.seed, return_=e.return_, outcome=e.outcome,
        terminated=e.terminated, truncated=e.truncated, episode_steps=e.length,
        episode_seconds=e.length*dt, stride=stride, speed=speed, hold_ms=durations[-1],
        selected_steps=indices, timing='Episode time / speed; nearest10ms GIF delays; explicit final-state hold.',
        metadata=record.metadata)
    return write_frames(frames,durations,path,manifest)


def write_frames(frames,durations,path,metadata):
    """Shared encoder for episode time, evaluation counts or checkpoint progress.

    Callers must name their clock and supply whole GIF-centisecond delays. The
    encoder owns palettes, encoded-count/timing checks, hashes and safe writes.
    """
    from recordings.core import _json_value
    _json_value(metadata)
    if metadata.get('clock') not in ('episode','training_interactions','evaluation_episodes'):
        raise ValueError('explicit animation clock required')
    path=Path(path);sidecar=path.with_suffix(path.suffix+'.json')
    if path.exists() or sidecar.exists():raise FileExistsError('choose new GIF/sidecar paths')
    if not frames or len(frames)!=len(durations):raise ValueError('one duration per nonempty image sequence')
    if any(type(t) is not int or t!=_duration(t) for t in durations):raise ValueError('use whole10ms GIF delays')
    if any(not isinstance(f,Image.Image) or f.size!=frames[0].size for f in frames):
        raise ValueError('all frames must have the same dimensions')
    frames=[f.convert('RGB') for f in frames]
    # A palette sampled across every frame avoids dropping colors that only
    # appear late in an episode (e.g. an engine flame or ending label).
    sheet = Image.new('RGB', (32, 32*len(frames)))
    for i, frame in enumerate(frames):
        sheet.paste(frame.resize((32, 32)), (0, 32*i))
    palette = sheet.quantize(colors=128)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    buffer = BytesIO()
    indexed[0].save(buffer, format='GIF', save_all=True, append_images=indexed[1:],
                    duration=durations, loop=0, disposal=2, optimize=False)
    payload = buffer.getvalue()
    with Image.open(BytesIO(payload)) as gif:
        encoded_count = gif.n_frames
        encoded_duration = 0
        for i in range(gif.n_frames):
            gif.seek(i)
            encoded_duration += gif.info['duration']
    if encoded_duration != sum(durations):
        raise ValueError('encoded GIF did not preserve the declared timeline')
    manifest = dict(schema_version=1,file=path.name,**metadata,
        export_versions=dict(python=platform.python_version(),pillow=version('pillow'),matplotlib=version('matplotlib')),
        gif_sha256=hashlib.sha256(payload).hexdigest(),size=list(frames[0].size),
        frame_durations_ms=durations,selected_frames=len(frames),encoded_frames=encoded_count,
        encoded_duration_ms=encoded_duration)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(payload)
    with sidecar.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return manifest
