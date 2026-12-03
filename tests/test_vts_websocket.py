"""Real-socket regression tests for the VTS WebSocket transport."""

import asyncio
import importlib.util
from pathlib import Path
import socket
import sys
import threading
import time
import unittest

from websockets.asyncio.server import serve


_PATH = Path(__file__).resolve().parents[1] / "py" / "vtsUtils" / "vts_websocket.py"
_SPEC = importlib.util.spec_from_file_location("vts_websocket_under_test", _PATH)
transport = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = transport
_SPEC.loader.exec_module(transport)


class SocketPeer:
    """Run a loopback peer on its own loop, optionally refusing socket reads."""

    def __init__(self, pause_reads=False):
        self.pause_reads = pause_reads
        self.ready = threading.Event()
        self.connected = threading.Event()
        self.error = None
        self.loop = None
        self.websocket = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.ready.wait(5):
            raise AssertionError("WebSocket peer failed to start")
        if self.error:
            raise self.error

    def _run(self):
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            self.error = exc
            self.ready.set()
            self.connected.set()

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        # A small kernel receive buffer makes backpressure reproducible without
        # relying on the machine's default TCP buffer autotuning.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.setblocking(False)
        self.uri = "ws://127.0.0.1:%d" % listener.getsockname()[1]
        async with serve(self._handler, sock=listener, compression=None, max_size=None):
            self.ready.set()
            await self.stop.wait()
            if self.websocket is not None:
                self.websocket.transport.abort()

    async def _handler(self, websocket):
        self.websocket = websocket
        if self.pause_reads:
            websocket.transport.pause_reading()
        self.connected.set()
        await websocket.wait_closed()

    def send(self, message):
        if not self.connected.wait(5):
            raise AssertionError("WebSocket peer did not accept connection")
        if self.error:
            raise self.error
        future = asyncio.run_coroutine_threadsafe(self.websocket.send(message), self.loop)
        future.result(timeout=3)

    def close(self):
        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(5)
        if self.thread.is_alive():
            raise AssertionError("WebSocket peer did not stop")
        if self.error:
            raise self.error


class WebSocketTransportTests(unittest.TestCase):
    def setUp(self):
        self.peers = []

    def tearDown(self):
        for peer in self.peers:
            peer.close()

    def peer(self, pause_reads=False):
        peer = SocketPeer(pause_reads)
        self.peers.append(peer)
        return peer

    def start_upload(self, client):
        # No compression: repeated payloads still fill the actual TCP buffer.
        payload = b"x" * (256 * 1024)
        condition = threading.Condition()
        state = {"sent": 0, "error": None, "attempting_large_write": threading.Event()}
        finished = threading.Event()

        def upload():
            try:
                client.send(b"marker")
                with condition:
                    state["sent"] += 1
                    condition.notify_all()
                while True:
                    state["attempting_large_write"].set()
                    client.send(payload)
                    with condition:
                        state["sent"] += 1
                        condition.notify_all()
            except BaseException as exc:
                state["error"] = exc
            finally:
                finished.set()

        thread = threading.Thread(target=upload, daemon=True)
        thread.start()
        return thread, condition, state, finished

    def assert_upload_blocked(self, condition, state, finished):
        self.assertTrue(state["attempting_large_write"].wait(5), "large write was never attempted")
        deadline = time.monotonic() + 5
        with condition:
            while state["sent"] == 0 and not finished.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                condition.wait(remaining)
            self.assertGreater(state["sent"], 0, "no data was written to the socket")
            previous = state["sent"]
            while time.monotonic() < deadline and not finished.is_set():
                condition.wait(0.3)
                if state["sent"] == previous:
                    break
                previous = state["sent"]
            else:
                self.fail("upload did not encounter socket backpressure")
            self.assertFalse(finished.is_set(), "upload finished before backpressure was observed")

    def test_repeated_poll_timeouts_do_not_lose_or_duplicate_messages(self):
        peer = self.peer()
        with transport.connect(peer.uri, send_timeout=3, compression=None) as client:
            for expected in ("first", "second", "third"):
                for _ in range(3):
                    with self.assertRaises(TimeoutError):
                        client.recv(timeout=0.03)
                peer.send(expected)
                self.assertEqual(client.recv(timeout=2), expected)
            with self.assertRaises(TimeoutError):
                client.recv(timeout=0.03)
        # Explicit repeated close is safe after context-manager shutdown.
        client.close()
        self.assertFalse(client._thread.is_alive(), "adapter thread survived normal close")

    def test_receives_while_upload_is_backpressured_and_close_unblocks_it(self):
        peer = self.peer(pause_reads=True)
        manager = transport.connect(peer.uri, send_timeout=30, compression=None)
        client = manager.__enter__()
        writer = None
        try:
            self.assertTrue(peer.connected.wait(5))
            writer, condition, state, finished = self.start_upload(client)
            self.assert_upload_blocked(condition, state, finished)
            with condition:
                sent_before_result = state["sent"]
            peer.send("result while upload is blocked")
            self.assertEqual(client.recv(timeout=2), "result while upload is blocked")
            with condition:
                self.assertEqual(state["sent"], sent_before_result, "upload progressed while result was delivered")
            self.assertFalse(finished.is_set(), "writer unexpectedly stopped before close")
            close_done = threading.Event()
            close_errors = []

            def close_client():
                try:
                    client.close()
                except BaseException as exc:
                    close_errors.append(exc)
                finally:
                    close_done.set()

            closers = [threading.Thread(target=close_client, daemon=True) for _ in range(2)]
            for closer in closers:
                closer.start()
            self.assertTrue(close_done.wait(3), "close blocked behind the socket writer")
            for closer in closers:
                closer.join(3)
                self.assertFalse(closer.is_alive(), "concurrent close did not finish")
            self.assertFalse(close_errors, str(close_errors))
            self.assertTrue(finished.wait(3), "close did not stop the blocked writer")
            self.assertIsNotNone(state["error"])
            self.assertFalse(client._thread.is_alive(), "adapter thread survived abort")
        finally:
            # Abort the peer first if a failing implementation is stuck in close.
            peer.close()
            self.peers.remove(peer)
            if writer is not None:
                writer.join(3)

    def test_send_timeout_stops_backpressured_upload(self):
        peer = self.peer(pause_reads=True)
        manager = transport.connect(peer.uri, send_timeout=3, compression=None)
        client = manager.__enter__()
        writer = None
        try:
            self.assertTrue(peer.connected.wait(5))
            writer, condition, state, finished = self.start_upload(client)
            self.assert_upload_blocked(condition, state, finished)
            receiver_done = threading.Event()
            receiver_errors = []

            def receive():
                try:
                    client.recv(timeout=8)
                except BaseException as exc:
                    receiver_errors.append(exc)
                finally:
                    receiver_done.set()

            receiver = threading.Thread(target=receive, daemon=True)
            receiver.start()
            # Confirm a receive has actually been submitted before the send
            # deadline, so this checks wakeup of an already pending reader.
            deadline = time.monotonic() + 1
            while client._receive is None and time.monotonic() < deadline:
                if receiver_done.wait(0.01):
                    break
            self.assertIsNotNone(client._receive, "receiver was not pending")
            self.assertFalse(receiver_done.is_set(), "receiver finished before send timeout")
            self.assertTrue(finished.wait(6), "send timeout did not stop the writer")
            self.assertIsInstance(state["error"], transport.WebSocketSendTimeout)
            self.assertTrue(receiver_done.wait(3), "send timeout did not wake the receiver")
            self.assertEqual(len(receiver_errors), 1)
            self.assertIsInstance(receiver_errors[0], transport.WebSocketSendTimeout)
            self.assertFalse(client._thread.is_alive(), "adapter thread survived send timeout")
        finally:
            peer.close()
            self.peers.remove(peer)
            # Closing after abort must not hang even when the test failed.
            closer = threading.Thread(target=client.close, daemon=True)
            closer.start()
            closer.join(3)
            self.assertFalse(closer.is_alive(), "client cleanup did not finish")
            if writer is not None:
                writer.join(3)


if __name__ == "__main__":
    unittest.main()
