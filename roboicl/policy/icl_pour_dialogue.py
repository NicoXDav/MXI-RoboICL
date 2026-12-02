"""Stateful policy-side command/result bridge. Native execution stays remote."""
import json
from roboicl.icl_pour_tools import icl_parse_pour_call

class ICLPourDialogueMixin:
    def _dispatch_icl_pour(self, call):
        if self._icl_pour_pending is not None:
            raise RuntimeError('Previous task-local pour command has no execution receipt')
        try:
            command, arguments = icl_parse_pour_call(
                call['name'], json.loads(call['arguments']),
                self.dialogue_config.icl_pour_variant)
        except (ValueError, TypeError) as exc:
            result = {'executed_steps': 0, 'plan_ok': False, 'plan_fail_reason': 'invalid_arguments',
                      'detail': str(exc)[:300], 'observation_step': self.step}
            self.messages.append({'type': 'function_call_output', 'call_id': call['call_id'],
                                  'output': json.dumps(result)})
            self._log('icl_pour_calls.jsonl', {'call_id':call['call_id'], 'event':'rejected', **result})
            return self._provider_failure_hold('Invalid task-local pour arguments: ' + str(exc))
        envelope = {'kind': 'icl_pour_command', 'call_id': call['call_id'], 'reference_step': self.step,
                    'variant': self.dialogue_config.icl_pour_variant, 'command': command,
                    'arguments': arguments}
        self._icl_pour_pending = envelope
        self.consecutive_provider_failures = 0
        self._log('icl_pour_calls.jsonl', {'event':'dispatched', **envelope})
        return envelope

    def notify_icl_pour_result(self, obs):
        pending = self._icl_pour_pending
        if (pending is None or obs.get('call_id') != pending['call_id'] or
                obs.get('start_step') != pending['reference_step'] or
                obs.get('end_step') != self.step or type(obs.get('end_step')) is not int or
                not isinstance(obs.get('result'), dict) or type(obs.get('exit_code')) is not int):
            raise ValueError('Invalid or unmatched task-local pour execution receipt')
        start = pending['reference_step']
        records = [r for r in self.ledger if start < r['resulting_step'] <= self.step]
        if [r['resulting_step'] for r in records] != list(range(start + 1, self.step + 1)):
            raise ValueError('Task-local pour execution is missing native per-step receipts')
        receipt = {'command': pending['command'], 'executed_steps': self.step-start,
                   'executed_step_interval': [start, self.step], 'exit_code': obs['exit_code'],
                   'result': obs['result'], 'success': 'Not supplied; inspect current RGB.'}
        # Reject non-finite/malformed native results rather than corrupting wire JSON.
        encoded = json.dumps(receipt, allow_nan=False)
        self.messages.append({'type': 'function_call_output','call_id':pending['call_id'],'output':encoded})
        if self.step == start:
            self._icl_pour_zero_step_calls = self._icl_pour_zero_step_calls + 1 if self._icl_pour_zero_step_at == self.step else 1
            self._icl_pour_zero_step_at = self.step
        else:
            self._icl_pour_zero_step_calls = 0
            self._icl_pour_zero_step_at = self.step
            if self.live_memory:
                self.live_memory.capture(start, self.step, self.messages[self.live_history_tail_start:],
                    summary={'executed_steps':self.step-start,'predicted_steps':self.step-start,
                             'discarded_prediction_steps':0,
                             'execution_note':'ICL pour '+pending['command'],
                             'controller_interrupted':obs['exit_code']!=0})
            self.messages.append({'role':'user','content':self._observations([self.step])})
            self.live_history_tail_start = len(self.messages)
        self._log('icl_pour_calls.jsonl', {'event':'result','call_id':pending['call_id'], **receipt})
        self._icl_pour_pending = None
