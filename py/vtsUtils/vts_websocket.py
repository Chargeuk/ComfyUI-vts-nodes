"""Synchronous access to an asynchronous WebSocket with bounded writes."""
import asyncio
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager

from websockets.asyncio.client import connect as async_connect


class WebSocketSendTimeout(TimeoutError):
    """A write deadline expired and the connection was aborted."""


class _Connection:
    def __init__(self, uri, send_timeout, options):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="vts-websocket", daemon=True)
        self._lock = threading.Lock()
        self._recv_lock = threading.Lock()
        self._closed = threading.Event()
        self._closing = False
        self._sending = 0
        self._receive = None
        self._write_timed_out = False
        self._socket = None
        self._send_timeout = send_timeout
        self._close_timeout = options.get("close_timeout")
        if self._close_timeout is None:
            self._close_timeout = 10
        self._thread.start()
        try:
            self._socket = asyncio.run_coroutine_threadsafe(
                self._open(uri, options), self._loop).result()
        except BaseException:
            self._stop()
            raise

    async def _open(self, uri, options):
        return await async_connect(uri, **options)

    def _run(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(asyncio.wait(pending, timeout=1))
            try:
                self._loop.run_until_complete(
                    asyncio.wait_for(self._loop.shutdown_asyncgens(), timeout=1))
            except asyncio.TimeoutError:
                pass
            finally:
                self._loop.close()

    def _stop(self):
        self._loop.call_soon_threadsafe(self._loop.stop)
        # A broken callback must not block the caller indefinitely.
        self._thread.join(timeout=3)

    def _submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop)

    def _abort(self):
        # The callback runs on the socket loop, even when close races a send.
        def abort():
            transport = getattr(self._socket, "transport", None)
            if transport is not None:
                transport.abort()
        try:
            self._loop.call_soon_threadsafe(abort)
        except RuntimeError:
            # Another closer may already have stopped the loop.
            pass

    def send(self, message):
        with self._lock:
            if self._closing:
                raise RuntimeError("WebSocket is closed")
            self._sending += 1
            future = self._submit(self._socket.send(message))
        try:
            try:
                return future.result(timeout=self._send_timeout)
            except FutureTimeout:
                if future.done():
                    return future.result()
                # Cancelling send alone can leave the protocol unusable. Abort
                # the transport so both blocked writers and readers wake up.
                with self._lock:
                    self._write_timed_out = True
                self._abort()
                self.close()
                raise WebSocketSendTimeout("WebSocket send timed out") from None
        except BaseException:
            if not future.done():
                self._abort()
                self.close()
            raise
        finally:
            with self._lock:
                self._sending -= 1

    def _raise_write_timeout(self):
        with self._lock:
            timed_out = self._write_timed_out
        if timed_out:
            raise WebSocketSendTimeout("WebSocket send timed out") from None

    def recv(self, timeout=None):
        # Keep the same receive alive across polls: cancelling it can discard a
        # message at the timeout boundary and break ordered streaming.
        with self._recv_lock:
            self._raise_write_timeout()
            with self._lock:
                if self._closing:
                    raise RuntimeError("WebSocket is closed")
                if self._receive is None:
                    self._receive = self._submit(self._socket.recv())
                future = self._receive
            try:
                result = future.result(timeout=timeout)
            except FutureTimeout:
                self._raise_write_timeout()
                if not future.done():
                    raise TimeoutError("WebSocket receive timed out") from None
                self._receive = None
                return future.result()
            except BaseException:
                self._raise_write_timeout()
                if future.done():
                    self._receive = None
                raise
            self._raise_write_timeout()
            self._receive = None
            return result

    async def _graceful_close(self):
        await asyncio.wait_for(self._socket.close(), timeout=self._close_timeout)

    def close(self):
        with self._lock:
            if self._closing:
                owner = False
            else:
                self._closing = True
                owner = True
                sending = self._sending > 0
        if not owner:
            self._closed.wait(timeout=self._close_timeout + 4)
            return
        try:
            if sending:
                self._abort()
            future = self._submit(self._graceful_close())
            try:
                # Leave a small margin for scheduling the coroutine timeout.
                future.result(timeout=self._close_timeout + 1)
            except Exception:
                # Cleanup failures should not replace a streaming failure.
                self._abort()
            finally:
                self._stop()
        finally:
            self._closed.set()


@contextmanager
def connect(uri, *, send_timeout, **kwargs):
    socket = _Connection(uri, send_timeout, kwargs)
    try:
        yield socket
    except BaseException:
        try:
            socket.close()
        except Exception:
            pass
        raise
    else:
        socket.close()
