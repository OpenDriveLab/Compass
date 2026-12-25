"""Single-robot WebSocket server. Run with python -m compass.server."""

import asyncio
import base64
import io
import json
import math
import secrets
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from Compass.compass.inference import CompassEngine, View
from Compass.configs.data import DataConfig


def view(data):
    pose = data['pose']
    if not isinstance(pose, list) or len(pose) != 3 or not all(
        type(x) in (int, float) and math.isfinite(x) for x in pose
    ):
        raise ValueError('Expected finite [x, y, yaw]')
    raw = base64.b64decode(data['image'], validate=True)
    with Image.open(io.BytesIO(raw), formats=['JPEG']) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError('Image too large')
        image = ImageOps.exif_transpose(image).convert('RGB')
        w, h = image.size
        width, height = DataConfig.resolution
        # Crop to the training aspect ratio before resizing.
        cw, ch = min(w, round(h * width / height)), min(h, round(w * height / width))
        x, y = (w - cw) // 2, (h - ch) // 2
        image = image.crop((x, y, x + cw, y + ch)).resize((width, height), Image.Resampling.BICUBIC)
        return View(np.array(image), tuple(pose))


def observation(request):
    history = request.get('keyframes', [])
    keep = request.get('current_is_keyframe', False)
    if not isinstance(history, list) or len(history) >= DataConfig.num_und_history_frames or type(keep) is not bool:
        raise ValueError('Invalid keyframes')
    return dict(current=view(request['current_view']), keyframes=[view(v) for v in history], current_is_keyframe=keep)


class Server:
    def __init__(self, engine):
        self.engine = engine
        self.episode = None
        self.results = {}
        self.pending = asyncio.Queue(maxsize=1)
        self.active = False
        self.ended = False
        self.owner = None

    async def run(self):
        """One serial consumer. A reply is published before the remaining QA work finishes."""
        loop = asyncio.get_running_loop()
        while True:
            ws, result, inputs = await self.pending.get()
            self.active = True
            ids = dict(episode_id=self.episode, step_id=result['step_id'])

            async def emit(kind, **fields):
                result.update(fields)
                if fields.get('stop') or kind == 'error':
                    self.ended = True
                try:
                    async with asyncio.timeout(5):
                        await ws.send(json.dumps(dict(type=kind, **ids, **fields), allow_nan=False))
                except TimeoutError:
                    ws.transport.abort()
                except ConnectionClosed:
                    pass  # The result remains available via query.

            def publish(kind, value):
                asyncio.run_coroutine_threadsafe(emit(kind, **{kind: value}), loop).result()

            try:
                if self.ended:
                    await emit('error', code='episode_ended')
                else:
                    await asyncio.to_thread(self.engine.step, **inputs,
                                            on_actions=lambda a: publish('actions', a),
                                            on_stop=lambda b: publish('stop', b))
            except Exception:
                await emit('error', code='inference_failed')
            finally:
                result['done'] = True
                del inputs, ws
                self.active = False
                self.pending.task_done()

    async def handle(self, ws, msg):
        kind = msg['type']
        if kind == 'status':
            return dict(type='status', busy=self.active or not self.pending.empty())
        if kind == 'reset':
            text = msg['instruction']
            stages = msg.get('stages', [text])
            if (not isinstance(text, str) or not text.strip() or not isinstance(stages, list) or not stages
                    or not all(isinstance(s, str) and s.strip() for s in stages)
                    or len(text) + sum(map(len, stages)) > 8192 or 'plan' in msg):
                raise ValueError('Invalid instruction or stages')
            if self.owner not in (None, ws) or self.active or not self.pending.empty():
                return dict(type='error', code='episode_busy')
            self.engine.reset(text, stages)
            self.owner, self.episode = ws, secrets.token_hex(16)
            self.results.clear()
            self.ended = False
            return dict(type='reset', episode_id=self.episode, protocol_version=1)

        if self.episode is None or msg.get('episode_id') != self.episode:
            return dict(type='error', code='episode_not_found')
        if self.owner not in (None, ws):
            return dict(type='error', code='episode_busy')
        self.owner = ws
        if kind == 'flush':
            self.ended = True
            await self.pending.join()
            self.engine.clear()
            self.results.clear()
            episode, self.episode, self.owner = self.episode, None, None
            return dict(type='flush', episode_id=episode)

        step = msg['step_id']
        if type(step) is not int or step < 1:
            raise ValueError('Invalid step_id')
        ids = dict(episode_id=self.episode, step_id=step)
        if kind == 'query':
            if step not in self.results:
                return dict(type='error', code='unknown_step', **ids)
            return dict(type='query', **self.results[step])
        if kind != 'step':
            raise ValueError('Unknown request')
        if step != len(self.results) + 1:
            return dict(type='error', code='out_of_order', **ids)
        if self.ended:
            return dict(type='error', code='episode_ended', **ids)
        if self.pending.full():
            return dict(type='error', code='queue_full', **ids)
        inputs = await asyncio.to_thread(observation, msg)
        if self.ended:  # stop may arrive during JPEG decoding
            return dict(type='error', code='episode_ended', **ids)
        result = self.results[step] = dict(done=False, **ids)
        self.pending.put_nowait((ws, result, inputs))

    async def connect(self, ws):
        try:
            async for raw in ws:
                msg = None
                try:
                    msg = json.loads(raw)
                    reply = await self.handle(ws, msg)
                except (KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError, Image.DecompressionBombError):
                    reply = dict(type='error', code='invalid_request')
                    if isinstance(msg, dict) and type(msg.get('step_id')) is int:
                        reply.update(step_id=msg['step_id'])
                        if msg.get('episode_id') == self.episode:
                            reply['episode_id'] = self.episode
                if reply is not None:
                    await ws.send(json.dumps(reply))
        except ConnectionClosed:
            pass
        finally:
            if self.owner is ws:
                self.owner = None


def main(checkpoint: Path, guidance: float = 1.5):
    """Serve Compass 1 over WebSocket on all IPv4 interfaces (port 5811).

    Args:
        checkpoint: Local Compass 1 model directory or a checkpoint from training.
        guidance: Classifier-free guidance scale. Use 1.0 to skip the unconditional pass.
    """
    try:
        server = Server(CompassEngine(checkpoint, guidance))
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f'Could not start Compass 1: {exc}') from exc

    async def start():
        async with serve(server.connect, '0.0.0.0', 5811, max_size=32 << 20, compression=None, origins=[None]):
            print('Compass 1 listening on 0.0.0.0:5811', flush=True)
            await server.run()

    try:
        asyncio.run(start())
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        raise SystemExit(f'Could not start WebSocket server: {exc}') from exc


if __name__ == '__main__':
    import tyro

    tyro.cli(main)
