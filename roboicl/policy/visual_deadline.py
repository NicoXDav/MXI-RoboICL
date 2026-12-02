"""One absolute visual-decision deadline, including headers and body reads.

A daemon transport worker may finish late, but its result is never an action.
Until it exits, no further provider request is allowed on this model instance.
"""
import threading
import time

from .bounded_policy import RequestTransportError


class VisualRequestDeadline:
    def __init__(self):
        self.pending = None
        self.fatal = None

    def busy(self):
        return self.pending is not None and not self.pending['done'].is_set()

    def call(self, function, deadline, log, on_late_transport_error):
        if self.fatal is not None:
            raise self.fatal
        if self.pending is not None:
            job = self.pending
            if not job['done'].wait(max(0., deadline-time.monotonic())):
                raise RequestTransportError('Previous HTTP request still pending; no overlapping POST',
                                            retryable=True, error_code='timeout')
            self.pending = None
            log('late_result_discarded', action_dispatched=False)
            error = job.get('error')
            if error is not None and (not isinstance(error, RequestTransportError) or not error.retryable):
                self.fatal = error
                raise error
            if isinstance(error, RequestTransportError) and error.retryable:
                on_late_transport_error()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RequestTransportError('Shared query/act deadline exceeded before POST',
                                        retryable=True, error_code='timeout')
        job = {'done': threading.Event()}
        def run():
            try:
                job['value'] = function()
            except Exception as exc:
                job['error'] = exc
            finally:
                job['done'].set()
        thread = threading.Thread(target=run, daemon=True, name='roboicl-visual-http')
        thread.start()
        if not job['done'].wait(max(0., deadline-time.monotonic())) or time.monotonic() > deadline:
            self.pending = job
            log('request_quarantined', action_dispatched=False, provider_state='unknown')
            raise RequestTransportError('Whole visual decision deadline exceeded; late result quarantined',
                                        retryable=True, error_code='timeout')
        if 'error' in job:
            error = job['error']
            if not isinstance(error, RequestTransportError) or not error.retryable:
                self.fatal = error
            raise error
        return job['value']
