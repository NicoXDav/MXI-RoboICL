"""Bound HTTP socket I/O across upload, headers, JSON/SSE and error bodies.

urllib's timeout is per socket operation. A response can therefore keep a call
alive indefinitely by trickling headers or body bytes. Keep one absolute timer
and retain the underlying sockets before urllib returns a response object.
"""
from contextlib import contextmanager
from io import BytesIO
import http.client
import socket
import threading
import time
import urllib.error
import urllib.request


@contextmanager
def open_with_deadline(request, *, deadline, mode):
    expired = threading.Event()
    connections, responses = [], []
    lock = threading.Lock()

    def check():
        if expired.is_set() or (deadline is not None and time.monotonic() >= deadline):
            raise TimeoutError('HTTP request deadline exceeded')

    def abort():
        expired.set()
        with lock:
            sockets = [getattr(c, 'sock', None) for c in connections]
            for response in responses:
                raw = getattr(getattr(response, 'fp', None), 'raw', None)
                sockets.append(getattr(raw, '_sock', None))
        for connection in sockets:
            if isinstance(connection, socket.socket):
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def factory(cls):
        def connect(host, **kwargs):
            check()
            connection = cls(host, **kwargs)
            with lock:
                connections.append(connection)
            original_connect = connection.connect
            original_response = connection.getresponse

            def tracked_connect():
                check()
                original_connect()
                # DNS resolution itself is a platform operation; reject a late
                # connection before sending the request, even if DNS ran long.
                check()

            def tracked_response():
                response = original_response()
                with lock:
                    responses.append(response)
                check()
                return response

            connection.connect = tracked_connect
            connection.getresponse = tracked_response
            return connection
        return connect

    class HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(factory(http.client.HTTPConnection), req)

    class HTTPSConnection(http.client.HTTPSConnection):
        def connect(self):
            # HTTP CONNECT and TLS negotiation share the same deadline. Publish
            # the SSL socket before handshaking so the watchdog can interrupt it.
            http.client.HTTPConnection.connect(self)
            check()
            self.sock = self._context.wrap_socket(
                self.sock, server_hostname=self._tunnel_host or self.host,
                do_handshake_on_connect=False)
            check()
            if deadline is not None:
                self.sock.settimeout(max(0, deadline - time.monotonic()))
            self.sock.do_handshake()
            check()

    class HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(factory(HTTPSConnection), req, context=self._context)

    handlers = [HTTPHandler(), HTTPSHandler()]
    if mode == 'direct':
        handlers.append(urllib.request.ProxyHandler({}))
    elif mode != 'system':
        raise ValueError('network mode must be system or direct')
    timer = None
    check()
    timeout = None if deadline is None else deadline - time.monotonic()
    if timeout is not None:
        timer = threading.Timer(max(0, timeout), abort)
        timer.daemon = True
        timer.start()
    try:
        try:
            reply = urllib.request.build_opener(*handlers).open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            # Existing caller parses a bounded error body. Read it under this
            # same timer, then give it an in-memory body after sockets close.
            try:
                body = error.read(2048)
                check()
                buffered = urllib.error.HTTPError(error.url, error.code, error.msg,
                                                   error.headers, BytesIO(body))
            finally:
                error.close()
            raise buffered from error
        with reply:
            check()
            yield reply
            check()
    except Exception as error:
        if expired.is_set() or (deadline is not None and time.monotonic() >= deadline):
            raise TimeoutError('HTTP request deadline exceeded') from error
        raise
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        for connection in connections:
            connection.close()
