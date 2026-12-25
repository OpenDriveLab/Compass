"""WebSocket episode session with bounded sends and recoverable step replies."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from typing import Callable, List, Optional

from websockets.exceptions import ConnectionClosed, InvalidMessage
from websockets.sync.client import connect


class EpisodeWebSocket:
    """One episode, with a single pending inference and recoverable step replies.

    reset/flush are deliberately not retried: their outcome is ambiguous when the
    acknowledgement is lost, and repeating them would clear the step cache.
    A reconnect during step recovery must keep the server's current episode.
    """

    def __init__(
        self,
        server: str,
        stop_robot: Callable[[], None],
        action_timeout: float = 15.0,
        connect_timeout: float = 10.0,
        reconnect_delay: float = 2.0,
        send_timeout: float = 5.0,
        interrupt_motion: Optional[Callable[[], None]] = None,
    ):
        self.server = server
        self.stop_robot = stop_robot
        self.interrupt_motion = interrupt_motion or stop_robot
        self.action_timeout = action_timeout
        self.connect_timeout = connect_timeout
        self.reconnect_delay = reconnect_delay
        self.send_timeout = send_timeout
        self.ws = None
        self.episode_id: Optional[str] = None
        self.next_step_id = 1
        self._episode_active = False
        self._reader = None
        self._finished = threading.Event()

    def __enter__(self):
        self._connect_until_ready()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.stop_robot()
        self._finished.set()
        self.close(force=self._reader is not None)
        if self._reader is not None:
            self._reader.join()

    def close(self, force: bool = False) -> None:
        ws, self.ws = self.ws, None
        if ws is not None:
            if force:
                # Tear down TCP immediately instead of waiting for a close handshake.
                try:
                    ws.socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                ws.close()
            except (ConnectionClosed, OSError, TimeoutError):
                pass

    def _connect_until_ready(self) -> None:
        while self.ws is None:
            try:
                print(f"🌐 [WEBSOCKET] Connecting to {self.server}...", flush=True)
                self.ws = connect(
                    self.server,
                    max_size=128 * 1024 * 1024,
                    open_timeout=self.connect_timeout,
                    close_timeout=2.0,
                )
                print("✅ [WEBSOCKET] Connected.", flush=True)
            except (ConnectionClosed, OSError, TimeoutError, InvalidMessage) as exc:
                self.stop_robot()
                print(
                    f"⚠️ [WEBSOCKET] Connection failed: {exc}; "
                    f"retrying in {self.reconnect_delay:g}s (Ctrl+C to stop).",
                    flush=True,
                )
                time.sleep(self.reconnect_delay)

    def _send(self, message: str, label: str) -> None:
        """Bound blocking sendall without changing the shared socket's timeout.

        The sync receiver uses the same socket. Setting its timeout would also
        break healthy idle receives, so a watchdog shuts down only this captured
        connection when sending exceeds the deadline.
        """
        ws = self.ws
        lock = threading.Lock()
        finished = False
        expired = False

        def interrupt_send() -> None:
            nonlocal expired
            with lock:
                if finished:
                    return
                expired = True
                print(f"⚠️ [{label}] Send timeout after {self.send_timeout:g}s; forcing TCP shutdown.", flush=True)
                try:
                    ws.socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        print(f"📤 [{label}] Sending (timeout={self.send_timeout:g}s)...", flush=True)
        watchdog = threading.Timer(self.send_timeout, interrupt_send)
        watchdog.daemon = True
        watchdog.start()
        try:
            ws.send(message)
        finally:
            watchdog.cancel()
            with lock:
                finished = True
                if expired:
                    raise TimeoutError(f"[{label}] Send exceeded {self.send_timeout:g}s")
        print(f"✅ [{label}] Send complete; waiting for reply (timeout={self.action_timeout:g}s).", flush=True)

    def _exchange(self, message: str) -> dict:
        label = json.loads(message)["type"].upper()
        self._send(message, label)
        deadline = time.monotonic() + self.action_timeout
        while True:
            try:
                reply = self._decode(self.ws.recv(timeout=max(0.0, deadline - time.monotonic())))
            except TimeoutError:
                print(f"⚠️ [{label}] Receive timeout after {self.action_timeout:g}s; not retrying this state-changing request.", flush=True)
                self.close(force=True)
                raise
            if reply.get('type') == 'error':
                raise RuntimeError(f"Server error: {reply.get('code')}")
            return reply

    @staticmethod
    def _decode(raw_reply) -> dict:
        reply = json.loads(raw_reply)
        if not isinstance(reply, dict):
            raise RuntimeError(f"Expected a JSON object from server, got: {reply!r}")
        return reply

    def reset(self, instruction: str, stages: Optional[List[str]] = None) -> None:
        payload = {"type": "reset", "instruction": instruction}
        if stages is not None:
            payload["stages"] = stages
        self._episode_active = False
        reply = self._exchange(json.dumps(payload))
        if reply.get("type") != "reset" or reply.get('protocol_version') != 1:
            raise RuntimeError(f"Unexpected reply to reset: {reply}")
        self.episode_id = reply.get('episode_id')
        if not isinstance(self.episode_id, str) or not self.episode_id:
            raise RuntimeError('Missing episode_id')
        self.next_step_id = 1
        self._episode_active = True

    def _receive(self, step_id, timeout):
        reply = self._decode(self.ws.recv(timeout=timeout))
        if reply.get('type') == 'error' and reply.get('code') != 'unknown_step':
            raise RuntimeError(f"Server error: {reply.get('code')}")
        if (reply.get('episode_id') != self.episode_id or type(reply.get('step_id')) is not int
                or reply['step_id'] != step_id):
            raise RuntimeError('Unexpected episode or step ID')
        if 'stop' in reply and type(reply['stop']) is not bool:
            raise RuntimeError('Expected a boolean stop decision')
        return reply

    @staticmethod
    def _validate_actions(actions):
        if not isinstance(actions, list) or len(actions) != 12:
            raise RuntimeError("Expected exactly 12 actions from server.")
        for action in actions:
            if not isinstance(action, list) or len(action) != 3:
                raise RuntimeError(f"Expected an action [dx, dy, dyaw], got: {action!r}")
            for value in action:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise RuntimeError(f"Invalid action value: {value!r}")

    def _recover(self, step_id, original=None):
        """A replacement socket must poll: live replies go to the original socket."""
        query = json.dumps(dict(type='query', episode_id=self.episode_id, step_id=step_id))
        while True:
            self.close(force=True)
            self._connect_until_ready()
            deadline = time.monotonic() + self.action_timeout
            try:
                while True:
                    self._send(query, 'QUERY')
                    reply = self._receive(step_id, max(0, deadline - time.monotonic()))
                    if reply.get('type') == 'error' and reply.get('code') == 'unknown_step' and original:
                        self._send(original, 'RESEND')
                        return self._receive(step_id, self.action_timeout)
                    if reply.get('type') != 'query' or 'code' in reply:
                        raise RuntimeError(f'Failed to recover step: {reply}')
                    if 'stop' in reply:
                        return reply
                    if reply.get('done') or time.monotonic() >= deadline:
                        raise RuntimeError('Missing stop decision during recovery')
                    time.sleep(0.05)
            except (ConnectionClosed, OSError, TimeoutError):
                continue

    def step(self, payload: dict) -> dict:
        """Return actions immediately. Only the reader thread receives until wait_stop()."""
        if not self._episode_active or self._reader is not None:
            raise RuntimeError('Expected reset or completion of the previous step')
        step_id = self.next_step_id
        message = json.dumps(dict(payload, type='step', episode_id=self.episode_id, step_id=step_id))
        try:
            self._send(message, f'STEP {step_id}')
            reply = self._receive(step_id, self.action_timeout)
        except (ConnectionClosed, OSError, TimeoutError):
            self.stop_robot()
            reply = self._recover(step_id, message)
        if reply.get('type') not in ('actions', 'query'):
            raise RuntimeError(f'Expected actions: {reply}')
        self._validate_actions(reply.get('actions'))
        self.next_step_id += 1
        self._stop = reply.get('stop')
        self._failure = None
        self._finished.clear()
        if self._stop is True:
            self.interrupt_motion()
        self._reader = threading.Thread(target=self._listen, args=(step_id,), daemon=True)
        self._reader.start()
        return reply

    def _listen(self, step_id):
        try:
            if self._stop is None:
                reply = self._receive(step_id, self.action_timeout)
                if reply.get('type') != 'stop' or 'stop' not in reply:
                    raise RuntimeError('Expected stop decision')
                self._stop = reply['stop']
                if self._stop:
                    self.interrupt_motion()
            # A disconnect or late QA error must also interrupt a moving robot.
            while not self._stop and not self._finished.is_set():
                try:
                    self._receive(step_id, 0.02)
                except TimeoutError:
                    continue
                raise RuntimeError('Unexpected extra step reply')
        except Exception as exc:
            self._failure = exc
            self.interrupt_motion()

    def wait_stop(self) -> bool:
        self._finished.set()
        self._reader.join()
        self._reader = None
        if isinstance(self._failure, (ConnectionClosed, OSError, TimeoutError)):
            # The interrupted chunk was already handed to the controller. Never replay it.
            self._stop = self._recover(self.next_step_id - 1)['stop']
        elif self._failure is not None:
            raise self._failure
        return self._stop

    def flush(self) -> None:
        reply = self._exchange(json.dumps({"type": "flush", "episode_id": self.episode_id}))
        if reply.get("type") != "flush" or reply.get('episode_id') != self.episode_id:
            raise RuntimeError(f"Unexpected reply to flush: {reply}")
        self._episode_active = False
