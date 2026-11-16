"""Checks for the notebook conversion; API calls are isolated from the network."""
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'KAIROS_Anchor8.py'


class ConversionTests(unittest.TestCase):
    def load(self):
        self.assertTrue(SCRIPT.is_file(), 'The Python replacement has not been created')
        spec = importlib.util.spec_from_file_location('kairos_anchor8', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_import_and_original_solver_self_tests(self):
        k = self.load()
        result = unittest.TestResult()
        unittest.defaultTestLoader.loadTestsFromTestCase(k.Anchor8Tests).run(result)
        self.assertTrue(result.wasSuccessful(), (result.errors, result.failures))
        self.assertEqual(result.testsRun, 7)

    def test_agent_uses_gemini_and_preserves_schema(self):
        k = self.load()
        calls = []
        def gemini(model, instruction, content, schema):
            calls.append((model, instruction, content, schema))
            return {'status': 'accepted'}
        backend = types.SimpleNamespace(gemini=gemini, MOCK=False)
        with patch.object(k, 'load_curator', return_value=backend):
            client = k.GeminiAgent(model='gemini-3.5-flash-lite', request_interval=0)
            raw, seconds = client.generate('A test prompt', 'dung_direct')
        self.assertEqual(json.loads(raw), {'status': 'accepted'})
        self.assertGreaterEqual(seconds, 0)
        self.assertEqual(calls[0][0], 'gemini-3.5-flash-lite')
        self.assertEqual(calls[0][2], {'prompt': 'A test prompt'})
        expected = {key: value for key, value in k.SCHEMAS['dung_direct'].items()
                    if key != 'additionalProperties'}
        self.assertEqual(calls[0][3], expected)

    def test_gemini_schema_preserves_nested_requirements_without_unsupported_field(self):
        k = self.load()
        original = json.dumps(k.SCHEMAS['dung_formal'], sort_keys=True)
        schema = k.gemini_schema(k.SCHEMAS['dung_formal'])
        self.assertNotIn('additionalProperties', json.dumps(schema))
        self.assertEqual(schema['required'], ['relations', 'status'])
        relation = schema['properties']['relations']['items']
        self.assertEqual(relation['required'], ['id', 'source', 'target', 'evidence'])
        self.assertEqual(schema['properties']['status']['enum'], list(k.DUNG))
        self.assertEqual(json.dumps(k.SCHEMAS['dung_formal'], sort_keys=True), original)

    def test_exhausted_api_cannot_be_counted_as_prediction(self):
        k = self.load()
        backend = types.SimpleNamespace(gemini=lambda *args: [], MOCK=False)
        with patch.object(k, 'load_curator', return_value=backend):
            client = k.GeminiAgent(request_interval=0)
            with self.assertRaisesRegex(RuntimeError, 'Gemini'):
                client.generate('test', 'dung_direct')

    def test_nvidia_curator_wraps_one_answer_and_keeps_original_schema(self):
        k = self.load()
        calls = []
        def nvidia(model, instruction, content, schema):
            calls.append((model, instruction, content, schema))
            return [{'status': 'rejected'}]
        backend = types.SimpleNamespace(nvidia=nvidia, MOCK=False,
                                        NVIDIA_KEY_FILE=Path('/unused/test-key'))
        with patch.object(k, 'load_curator', return_value=backend):
            client = k.NvidiaAgent(model='moonshotai/kimi-k2.6', request_interval=0)
            raw, _ = client.generate('Alice attacks Bob.', 'dung_direct')
        self.assertEqual(json.loads(raw), {'status': 'rejected'})
        self.assertEqual(client.arm_prefix, 'Kimi')
        self.assertEqual(calls[0][0], 'moonshotai/kimi-k2.6')
        self.assertEqual(calls[0][2], {'prompt': 'Alice attacks Bob.'})
        self.assertEqual(calls[0][3]['type'], 'array')
        self.assertEqual(calls[0][3]['items'], k.SCHEMAS['dung_direct'])
        self.assertEqual(calls[0][3]['minItems'], 1)
        self.assertEqual(calls[0][3]['maxItems'], 1)

    def test_nvidia_does_not_silently_accept_empty_or_multiple_results(self):
        k = self.load()
        for result in ([], [{'status': 'accepted'}, {'status': 'rejected'}], {}):
            backend = types.SimpleNamespace(nvidia=lambda *_, result=result: result,
                                            MOCK=False, NVIDIA_KEY_FILE=Path('/unused/test-key'))
            with patch.object(k, 'load_curator', return_value=backend):
                client = k.NvidiaAgent(request_interval=0)
                with self.assertRaisesRegex(RuntimeError, 'NVIDIA'):
                    client.generate('test', 'dung_direct')

    def test_kimi_checkpoints_and_report_use_kimi_arms(self):
        k = self.load()
        case = dict(id='example', group='test', split='holdout', gold='rejected',
                    text='Alice attacks Bob.', query='Bob', names=['Alice', 'Bob'],
                    meta=False, gold_relations=[('r1', 'Alice', 'Bob')])
        class Client:
            arm_prefix = 'Kimi'
            def generate(self, text, schema_key):
                obj = {'status': 'rejected'}
                if schema_key.endswith('formal'):
                    obj['relations'] = [dict(id='r1', source='Alice', target='Bob', evidence='Alice attacks Bob.')]
                return json.dumps(obj), .01
        with tempfile.TemporaryDirectory() as tmp:
            rows = k.run_task([case], 'dung', Path(tmp), Client())
            self.assertEqual({r['arm'] for r in rows}, {'Kimi_direct', 'Kimi_formal', 'KAIROS_reified'})
            self.assertEqual(len(k.run_task([case], 'dung', Path(tmp), Client())), 3)
            paired = k.report_task(rows, 'KAIROS_reified')['all']['paired']
            self.assertEqual({p['baseline'] for p in paired}, {'Kimi_direct', 'Kimi_formal'})

    def test_existing_curator_and_genai_sdk_agree_on_contract(self):
        try:
            from google import genai
        except ImportError:
            self.skipTest('SDK Gemini absent de cet environnement')
        k = self.load()
        if not k.DEFAULT_AGENT_PATH.is_file():
            self.skipTest('Agent externe absent de cet environnement')
        captured = []
        class Models:
            def generate_content(self, **kwargs):
                captured.append(kwargs)
                return types.SimpleNamespace(text='{"status":"accepted"}')
        sdk_client = types.SimpleNamespace(models=Models())
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / 'key'
            key.write_text('test-key')
            with patch.object(genai, 'Client', return_value=sdk_client):
                client = k.GeminiAgent(key_file=key, request_interval=0)
                raw, _ = client.generate('Alice supports Bob.', 'dung_direct')
        self.assertEqual(json.loads(raw)['status'], 'accepted')
        self.assertEqual(captured[0]['model'], k.DEFAULT_MODEL)
        expected = {key: value for key, value in k.SCHEMAS['dung_direct'].items()
                    if key != 'additionalProperties'}
        self.assertEqual(captured[0]['config']['response_schema'], expected)
        self.assertEqual(captured[0]['config']['response_mime_type'], 'application/json')

    def test_horn_formalization_generates_certified_text(self):
        k = self.load()
        case = dict(id='horn-1', group='ProofWriter-OWA', split='holdout', gold='false',
                    text='Alice likes Bob. Bob is kind. Whoever likes someone kind is not angry.',
                    query='Alice is angry.')
        obj = dict(status='unknown', facts=['likes(alice,bob)', 'kind(bob)'],
                   rules=[{'if': ['likes(?x,?y)', 'kind(?y)'], 'then': '!angry(?x)'}],
                   query='angry(alice)')
        rows = k.decode(case, 'horn', True, json.dumps(obj), .01)
        self.assertEqual(rows[0]['prediction'], 'unknown')
        self.assertEqual(rows[1]['prediction'], 'false')
        self.assertTrue(rows[1]['verified'])
        self.assertIn('!angry(alice) follows from', rows[1]['certified_text'])

    def test_incomplete_formal_checkpoint_reuses_saved_json(self):
        k = self.load()
        case = k.build_dung_cases(quick=True)[0]
        raw = json.dumps({'status': 'accepted', 'relations': []})
        rows = (k.decode(case, 'dung', False, '{"status":"accepted"}', .01)
                + k.decode(case, 'dung', True, raw, .02)[:1])
        class Client:
            def generate(self, *_):
                raise AssertionError('A saved formalization must not trigger an API call')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'dung_predictions.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            completed = k.run_task([case], 'dung', Path(tmp), Client())
        self.assertEqual(len(completed), 3)
        self.assertEqual(completed[-1]['raw'], raw)

    def test_built_corpora_have_valid_independent_gold(self):
        k = self.load()
        for quick in (True, False):
            cases = k.build_dung_cases(quick=quick)
            self.assertEqual(len({c['id'] for c in cases}), len(cases))
            self.assertGreater(len(cases), 20)
            for case in cases:
                self.assertEqual(k.dialectic(case['names'], case['gold_relations'],
                                             case['query'])['prediction'], case['gold'])

    def test_proofwriter_manifest_and_distinct_theory_holdout(self):
        k = self.load()
        class Dataset(list):
            def shuffle(self, seed):
                return self
        rows = Dataset([
            dict(id=ident, theory=f'Legacy theory {i}.', question=query,
                 answer=k.HORN[i % 3], QDep=1)
            for i, (ident, query) in enumerate(k.REGRESSION_KEYS)])
        rows.extend(dict(id=f'Fresh-OWA-{i}', theory=f'Fresh theory {i}.',
                         question='Alice is kind.', answer=k.HORN[i % 3], QDep=1)
                    for i in range(6))
        stub = types.ModuleType('datasets')
        stub.load_dataset = lambda *args, **kwargs: rows
        with patch.dict('sys.modules', {'datasets': stub}):
            cases = k.proof_cases(quick=True)
        self.assertEqual(len(cases), 12)
        holdout = [c for c in cases if c['split'] == 'holdout']
        self.assertEqual(len({c['text'] for c in holdout}), 6)
        self.assertEqual({label: sum(c['gold'] == label for c in holdout)
                          for label in k.HORN}, dict.fromkeys(k.HORN, 2))

    def test_paired_run_uses_same_formalization_and_resumes(self):
        k = self.load()
        case = dict(id='example', group='test', split='holdout', gold='rejected',
                    text='Alice challenges Bob.', query='Bob', names=['Alice', 'Bob'],
                    meta=False, gold_relations=[('r1', 'Alice', 'Bob')])
        class Client:
            def __init__(self): self.calls = []
            def generate(self, text, schema_key):
                self.calls.append((text, schema_key))
                obj = {'status': 'accepted'}
                if schema_key.endswith('formal'):
                    obj['relations'] = [dict(id='r1', source='Alice', target='Bob', evidence='Alice challenges Bob.')]
                return json.dumps(obj), .01
        client = Client()
        with tempfile.TemporaryDirectory() as tmp:
            rows = k.run_task([case], 'dung', Path(tmp), client)
            self.assertEqual(len(rows), 3)
            by_arm = {r['arm']: r for r in rows}
            self.assertEqual(by_arm['Gemini_formal']['prediction'], 'accepted')
            self.assertEqual(by_arm['KAIROS_reified']['prediction'], 'rejected')
            self.assertEqual(by_arm['Gemini_formal']['raw'], by_arm['KAIROS_reified']['raw'])
            self.assertTrue(by_arm['KAIROS_reified']['verified'])
            resumed = k.run_task([case], 'dung', Path(tmp), client)
            self.assertEqual(len(client.calls), 2)
            self.assertEqual(json.loads(json.dumps(rows)), resumed)
            report = k.write_report(rows, [], [case], [], Path(tmp), plot=False)
            self.assertEqual(report['dung']['all']['metrics'][0]['n'], 1)
            for name in ('summary.json', 'dung_cases.json', 'proofwriter_cases.json', 'predictions.csv'):
                self.assertTrue((Path(tmp) / name).is_file())
        for text, _ in client.calls:
            self.assertNotIn('gold', text)
            self.assertNotIn('gold_relations', text)

    def test_failure_keeps_completed_case_and_does_not_write_empty_answer(self):
        k = self.load()
        cases = k.build_dung_cases(quick=True)[:2]
        class Client:
            def __init__(self): self.count = 0
            def generate(self, text, schema_key):
                self.count += 1
                if self.count == 2: raise RuntimeError('Gemini quota')
                return '{"status":"accepted"}', .01
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'quota'):
                k.run_task(cases, 'dung', Path(tmp), Client())
            rows = [json.loads(line) for line in (Path(tmp) / 'dung_predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['id'], cases[0]['id'])

    def test_broken_trailing_checkpoint_line_is_recoverable(self):
        k = self.load()
        cases = k.build_dung_cases(quick=True)[:1]
        class Client:
            def generate(self, text, schema_key):
                answer = {'status': 'accepted'}
                if schema_key.endswith('formal'): answer['relations'] = []
                return json.dumps(answer), .01
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'dung_predictions.jsonl'
            path.write_text('{"unfinished":')
            rows = k.run_task(cases, 'dung', Path(tmp), Client())
            self.assertEqual(len(rows), 3)
            self.assertEqual(len(k.run_task(cases, 'dung', Path(tmp), Client())), 3)


if __name__ == '__main__':
    unittest.main()
