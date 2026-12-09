import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import MagicMock, patch

from src.vllm_ar import VLLMARClient, metric_rows


ROOT = Path(__file__).resolve().parents[1]
SPECEDGE = ROOT / 'baselines/specedge'


class VLLMARTests(unittest.TestCase):
    def test_stream_counts_ids_even_without_text_and_requires_final_usage(self):
        client = VLLMARClient('http://localhost:40003', timeout=86400,
                              temperature=.7, top_k=0, top_p=.8)
        self.addCleanup(client.close)
        response = MagicMock()
        response.headers = {'Content-Type': 'text/event-stream'}
        response.__enter__.return_value = response
        packets = [dict(choices=[dict(token_ids=[10], text='')]),
                   dict(choices=[dict(token_ids=[13, 5], text='hello', finish_reason='stop')]),
                   dict(choices=[], usage=dict(completion_tokens=3, prompt_tokens=21))]
        lines = [b'data: ' + json.dumps(event).encode() for event in packets]
        events = []
        with patch.object(client.session, 'post', return_value=response) as post:
            response.iter_lines.return_value = iter([*lines, b'data: [DONE]'])
            result = client.generate(prompt='test', max_tokens=20, seed=12,
                                     on_token=lambda at, position: events.append((at, position)))
            self.assertEqual(result['output_token_ids'], [10, 13, 5])
            self.assertEqual(result['generated_tokens'], 3)
            self.assertEqual(result['input_token_count'], 21)
            self.assertEqual([event[1] for event in events], [1, 3])
            self.assertEqual(result['edge_first_token_monotonic_s'], events[0][0])
            self.assertTrue(post.call_args.kwargs['json']['return_token_ids'])
            response.iter_lines.return_value = iter(lines[:2])
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                client.generate(prompt='test', max_tokens=20, seed=12)
            response.iter_lines.return_value = iter([*lines[:2], b'data: [DONE]'])
            with self.assertRaisesRegex(RuntimeError, 'final usage'):
                client.generate(prompt='test', max_tokens=20, seed=12)

    def test_native_prometheus_observation_preserves_series_labels(self):
        rows = list(metric_rows('vllm:generation_tokens_total{engine="0"} 123\n'
                                'vllm:num_requests_running{engine="0"} 42\n'
                                'vllm:kv_cache_usage_perc{engine="0"} NaN\n', 'run', 12.5))
        self.assertEqual([r['value'] for r in rows], [123, 42])
        self.assertEqual(rows[0]['labels'], '{engine="0"}')
        self.assertEqual(rows[0]['run_id'], 'run')


@unittest.skipUnless((SPECEDGE / 'official/src/log.py').is_file(), 'requires the pinned checkout')
class SpecEdgeGateSmoke(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.edge = self.directory / 'run/edge'
        self.edge.mkdir(parents=True)
        self.workers = []
        self.addCleanup(self._stop_workers)
        self.worker = self.directory / 'worker.py'
        self.worker.write_text(textwrap.dedent(f'''\
            import errno
            import multiprocessing
            from pathlib import Path
            import sys

            from python_compat import client_log_config, load_official_logging
            from src.final_metrics import await_measurement

            load_official_logging(Path({str(SPECEDGE / 'official/src')!r}))
            import log

            def no_queue(*args, **kw):
                raise OSError(errno.ENOSPC, 'injected logging queue resource exhaustion')

            multiprocessing.Queue = no_queue
            worker = int(sys.argv[1])
            directory = Path(sys.argv[2])
            if sys.argv[3] == 'legacy':
                log.configure_logging(log.get_default_log_config(directory, f'legacy-{{worker}}'))
            log.configure_logging(client_log_config(log, directory, f'worker-{{worker}}'))
            log.get_logger().debug('readying %s', worker)
            log.get_result_logger().log({{'worker': worker}})
            await_measurement(directory, worker)
        '''))
        self.env = {**os.environ, 'PYTHONPATH': os.pathsep.join(map(str, (ROOT, SPECEDGE / 'integration', SPECEDGE / 'official/src'))),
                    'FASTSD_FINAL_GATE_TIMEOUT_S': '25'}

    def _stop_workers(self):
        for worker in self.workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in self.workers:
            worker.wait(timeout=5)

    def _launch(self, worker, mode='direct'):
        return [sys.executable, str(self.worker), str(worker), str(self.edge), mode]

    def _gate(self, count, *, deadline=20, edge_status='running', target_status='running'):
        source = (ROOT / 'scripts/zjh_ab/runall_five.sh').read_text()
        gates = source[source.index('edge_gate_readiness() {'):source.index('wait_edges() {')]
        setup = textwrap.dedent('''\
            set -euo pipefail
            REPORT_ROOT="$1"; N1_EXP_ROOT="$1/$2"; RUN_TAG="$2"; N1_DRAFTS="$3"; READY_TIMEOUT="$4"
            N2_DRAFTS=0; N3_DRAFTS=0; N4_DRAFTS=0
            N1_HOST=local; N2_HOST=; N3_HOST=; N4_HOST=
            N2_EXP_ROOT=; N3_EXP_ROOT=; N4_EXP_ROOT=
            N1_PY=; N2_PY=; N3_PY=; N4_PY=
            N1_REPO=; N2_REPO=; N3_REPO=; N4_REPO=
            LOCAL_PY="$5"; EDGE_TEST_STATUS="$6"; TARGET_TEST_STATUS="$7"
            TARGET_STATE=target; GPU_HOST=local; GPU_PY=; GPU_REPO=
            WINDOW_MODE=0; DATASET_ASSIGNMENT=replicate; FINAL_GATE_LEAD_S=5
            log() { printf '%s\\n' "$*"; }
            remote_command() { shift; "$@"; }
            job_status() { if [[ "$4" == target ]]; then echo "$TARGET_TEST_STATUS"; else echo "$EDGE_TEST_STATUS"; fi; }
        ''')
        return subprocess.run(['bash', '-c', setup + gates + '\nrelease_measurement run || { echo "$ROUND_FAILURE_REASON"; exit 1; }',
                               '_', str(self.directory.parent), self.directory.name, str(count), str(deadline),
                               sys.executable, edge_status, target_status], text=True, capture_output=True, timeout=deadline + 5)

    @unittest.skipIf(sys.version_info >= (3, 12), 'checks the Python 3.10/3.11 queue compatibility path')
    def test_legacy_queue_error_masks_resource_failure(self):
        result = subprocess.run(self._launch(0, 'legacy'), env=self.env, text=True, capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unable to configure handler 'queue_handler'", result.stderr)
        self.assertIn('injected logging queue resource exhaustion', result.stderr)
        self.assertFalse((self.edge / 'ready-0').exists())

    def test_client_logging_and_gate_at_scale(self):
        count = int(os.environ.get('FASTSD_GATE_SMOKE_WORKERS', '8'))
        for worker in range(count):
            self.workers.append(subprocess.Popen(self._launch(worker), env=self.env))
        result = self._gate(count)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f'ready={count}/{count} missing_workers=none', result.stdout)
        for worker_id, worker in enumerate(self.workers):
            self.assertEqual(worker.wait(timeout=6), 0)
            self.assertEqual(json.loads((self.edge / f'worker-{worker_id}.jsonl').read_text())['worker'], worker_id)

    def test_gate_identifies_missing_worker_and_target_exit_separately(self):
        self.workers.append(subprocess.Popen(self._launch(0), env=self.env))
        deadline = time.monotonic() + 4
        while not (self.edge / 'ready-0').exists() and time.monotonic() < deadline:
            time.sleep(.05)
        (self.edge / 'ready-99').touch()  # a stale/unexpected ID must not satisfy the gate
        result = self._gate(2, edge_status='7')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('node=node1 edge_status=7 ready=1/2 missing_workers=1', result.stdout)
        self.assertIn('edge_exited_before_gate', result.stdout)
        self.assertFalse((self.edge / 'measurement-start').exists())
        result = self._gate(2, target_status='8')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('target_exited_before_gate', result.stdout)
        self.assertNotIn('edge_exited_before_gate', result.stdout)
