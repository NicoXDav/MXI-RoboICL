"""Real socket regressions for the phases before SSE reading starts."""
import json
import socket
from unittest.mock import patch
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from roboicl.policy import bounded_policy


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        try:
            if self.path == '/slow-headers':
                # Activity defeats an inactivity-only socket timeout.
                for byte in b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n':
                    self.wfile.write(bytes([byte])); self.wfile.flush(); time.sleep(.04)
                self.wfile.write(b'{}')
            elif self.path == '/slow-body':
                self.send_response(200); self.end_headers()
                for byte in b'{"status":"completed","output":[]}':
                    self.wfile.write(bytes([byte])); self.wfile.flush(); time.sleep(.04)
            elif self.path == '/slow-error':
                self.send_response(503); self.end_headers()
                for byte in b'{"error":"unavailable"}':
                    self.wfile.write(bytes([byte])); self.wfile.flush(); time.sleep(.04)
            else:
                self.send_response(200); self.end_headers()
                self.wfile.write(b'{"status":"completed","output":[]}')
        except (BrokenPipeError, ConnectionResetError):
            pass


class HTTPDeadlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def request(self, path):
        return urllib.request.Request(f'http://127.0.0.1:{self.server.server_port}{path}')

    def test_header_activity_cannot_extend_the_absolute_deadline(self):
        self.assert_deadline('/slow-headers')

    def test_json_body_activity_cannot_extend_the_absolute_deadline(self):
        self.assert_deadline('/slow-body')

    def test_error_body_activity_cannot_extend_the_absolute_deadline(self):
        self.assert_deadline('/slow-error')

    def assert_deadline(self, path):
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            with bounded_policy.open_with_deadline(self.request(path), deadline=start+.15, mode='direct') as reply:
                json.load(reply)
        self.assertLess(time.monotonic()-start, .75)

    def test_completed_json_is_unchanged(self):
        with bounded_policy.open_with_deadline(self.request('/ok'), deadline=time.monotonic()+1, mode='direct') as reply:
            self.assertEqual(json.load(reply), {'status':'completed','output':[]})

    def test_proxy_connect_and_tls_share_one_deadline(self):
        with socket.socket() as server:
            server.bind(('127.0.0.1', 0))
            server.listen()
            def serve():
                with server.accept()[0] as peer:
                    peer.recv(4096)
                    time.sleep(.35)
                    peer.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
                    time.sleep(.8)
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            request = urllib.request.Request('https://review.invalid/')
            request.set_proxy(f'127.0.0.1:{server.getsockname()[1]}', 'http')
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                with bounded_policy.open_with_deadline(request, deadline=start+.5, mode='system') as reply:
                    reply.read()
            self.assertLess(time.monotonic()-start, .7)
            thread.join(timeout=2)

    def test_https_handler_does_not_require_removed_hostname_attribute(self):
        original_init = urllib.request.HTTPSHandler.__init__
        def init(handler, *args, **kwargs):
            original_init(handler, *args, **kwargs)
            # Python 3.12 removed this private field and connection argument.
            if hasattr(handler, '_check_hostname'):
                del handler._check_hostname
        with patch.object(urllib.request.HTTPSHandler, '__init__', init):
            with patch.object(urllib.request.HTTPSHandler, 'do_open', side_effect=TimeoutError('sentinel')) as opened:
                with self.assertRaisesRegex(TimeoutError, 'sentinel'):
                    with bounded_policy.open_with_deadline(urllib.request.Request('https://review.invalid/'), deadline=time.monotonic()+1, mode='direct'):
                        pass
                self.assertNotIn('check_hostname', opened.call_args.kwargs)
