"""Regression tests for absolute SSE request deadlines."""

import json
import socket
import time
import unittest

from roboicl.policy.bounded_policy import read_sse_response


class _SocketReply:
    def __init__(self, connection):
        self.fp = connection.makefile('rb')

    def readline(self):
        return self.fp.readline()

    def close(self):
        self.fp.close()


def _event(kind, response):
    body = json.dumps({'type': kind, 'response': response}).encode('utf-8')
    return b'data: ' + body + b'\n\n'


class SSEDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.client, self.server = socket.socketpair()
        self.client.settimeout(5.0)
        self.reply = _SocketReply(self.client)
        self.addCleanup(self.server.close)
        self.addCleanup(self.client.close)
        self.addCleanup(self.reply.close)

    def test_absolute_deadline_interrupts_a_blocking_read(self):
        self.server.sendall(_event('response.created', {'id': 'resp_silent'}))
        records = []
        started = time.monotonic()

        with self.assertRaisesRegex(TimeoutError, 'SSE response deadline exceeded'):
            read_sse_response(
                self.reply,
                lambda event, **fields: records.append((event, fields)),
                started + 0.1,
            )

        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.08)
        self.assertLess(elapsed, 0.75)
        self.assertEqual(records, [
            ('sse_event', {
                'event_type': 'response.created',
                'response_id': 'resp_silent',
            }),
        ])

    def test_completed_response_before_deadline_is_accepted(self):
        response = {'id': 'resp_complete', 'status': 'completed', 'output': []}
        self.server.sendall(_event('response.completed', response))

        result = read_sse_response(self.reply, lambda *args, **kwargs: None,
                                   time.monotonic() + 1.0)

        self.assertEqual(result, response)


if __name__ == '__main__':
    unittest.main()
