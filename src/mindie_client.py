"""Client for the MindIE Service TGI streaming endpoint."""
import json
import time

import requests


class MindIEClient:
    def __init__(self, url, *, timeout, temperature, top_k, top_p):
        self.url = url.rstrip('/') + '/generate_stream'
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False
        self.parameters = {
            'details': True,
            'return_full_text': False,
            'repetition_penalty': 1.0,
            'do_sample': temperature > 0,
        }
        if temperature > 0:
            # MindIE's omitted top_k may come from generation_config.json.
            # MindIE clamps values at or above the vocabulary size to the full vocabulary.
            self.parameters.update(temperature=temperature, top_k=top_k or 2147483647)
            if 0 < top_p < 1:
                self.parameters['top_p'] = top_p

    def close(self):
        self.session.close()

    def generate(self, *, prompt, max_tokens, seed, on_token=None):
        payload = {'inputs': prompt, 'parameters': {
            **self.parameters, 'max_new_tokens': max_tokens, 'seed': seed,
        }}
        first_output = None
        output_ids = []
        with self.session.post(self.url, json=payload, stream=True, timeout=self.timeout,
                               headers={'Accept': 'text/event-stream'}) as response:
            response.raise_for_status()
            if response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower() != 'text/event-stream':
                raise RuntimeError('MindIE response must use text/event-stream')
            # A buffered non-chunked response can hide the first output event.
            chunk_size = None if response.headers.get('Transfer-Encoding', '').lower() == 'chunked' else 1
            for line in response.iter_lines(chunk_size=chunk_size):
                received_at = time.monotonic()
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                error = event.get('error') or event.get('err_msg')
                if error:
                    raise RuntimeError(f'MindIE generation failed: {error}')
                token = event.get('token') or {}
                ids = token.get('id', [])
                if type(ids) is int:
                    ids = [ids]
                if ids:
                    output_ids.extend(ids)
                    if on_token is not None:
                        on_token(received_at, len(output_ids))
                if first_output is None and (ids or token.get('text')) and token.get('special') is not True:
                    first_output = received_at
                details = event.get('details')
                if details is None:
                    continue
                count = details.get('generated_tokens')
                finish = details.get('finish_reason')
                if finish not in {'eos_token', 'length'} or type(count) is not int or not 0 <= count <= max_tokens:
                    raise RuntimeError(f'Invalid MindIE completion details: {details}')
                if on_token is not None and count != len(output_ids):
                    raise RuntimeError('MindIE final usage does not match streamed token IDs')
                return {
                    'generated_tokens': count,
                    'input_token_count': details.get('prompt_tokens'),
                    'finish_reason': finish,
                    'output_token_ids': output_ids or None,
                    'output_text': event.get('generated_text'),
                    'requested_seed': seed,
                    'served_seed': details.get('seed'),
                    'edge_first_token_monotonic_s': first_output if count else None,
                    'edge_completion_monotonic_s': received_at,
                    'status': 'ok',
                }
        raise RuntimeError('MindIE stream ended without final token metrics')
