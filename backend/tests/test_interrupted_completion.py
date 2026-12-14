import ast
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import Flask, jsonify, request
from services.dataset_metadata import DatasetMetadata
from services.query_router import QueryRouter
from services.rag_pipeline import RAGPipeline
from services.conversation_memory import ConversationMemory
from services.cache_service import CacheService
from services.pgvector_store import PGVectorStore
from services.tabular_prediction import predict


def dataset(tmp_path):
    path = tmp_path / 'pipeline/raw/cohort.csv'
    path.parent.mkdir(parents=True)
    path.write_text('patient_nbr,encounter_id,paid,time_in_hospital,outcome\n1,10,20,2,NO\n2,11,30,4,YES\n')
    return path


def add_layer(tmp_path, dataset_name, name, text):
    folder = tmp_path / 'metadata_layers'
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(text)
    registry = tmp_path / 'pipeline/metadata/metadata_layers.json'
    registry.parent.mkdir(parents=True, exist_ok=True)
    layers = json.loads(registry.read_text())['layers'] if registry.exists() else []
    layers.append({'dataset_filename': dataset_name, 'metadata_filename': name})
    registry.write_text(json.dumps({'layers': layers}))


def test_schema_scoped_docs_and_feature_plan(tmp_path):
    path = dataset(tmp_path)
    add_layer(tmp_path, path.name, 'cohort.md', 'Outcome YES means return within 30 days.')
    add_layer(tmp_path, 'other.csv', 'other.md', 'UNRELATED')
    metadata = DatasetMetadata(data_dir=tmp_path)
    schema = metadata.schema(path.name)
    assert schema['id_columns'] == ['patient_nbr', 'encounter_id']
    assert 'paid' not in schema['id_columns']
    plan = metadata.feature_plan(schema)
    assert plan['target'] == 'outcome'
    assert plan['features'] == ['paid', 'time_in_hospital']
    assert len(metadata.documents(path.name)) == 1
    path.write_text('patient_nbr,score,target\n1,2,YES\n')
    assert 'score' in metadata.schema(path.name)['columns']


def test_metadata_supports_excel(tmp_path):
    from openpyxl import Workbook
    path = tmp_path / 'cohort.xlsx'
    workbook = Workbook()
    workbook.active.append(['encounter_id', 'score', 'label'])
    workbook.active.append([1, 12, 'yes'])
    workbook.save(path)
    assert DatasetMetadata(data_dir=tmp_path).schema(path.name)['target_candidates'] == ['label']


def test_metadata_routing_distinguishes_definitions_from_prediction(tmp_path):
    path = dataset(tmp_path)
    schema = DatasetMetadata(data_dir=tmp_path).schema(path.name)
    router = QueryRouter()
    assert router.route('Average time_in_hospital', schema) == 'analytics'
    assert router.route('Explain time_in_hospital', schema) == 'knowledge_base'
    assert router.route('Predict outcome', schema) == 'predictive_agent'
    assert router.route('Count outcome YES', schema) == 'analytics'


def test_domain_metadata_reaches_normal_and_streaming_chat_without_index(tmp_path):
    path = dataset(tmp_path)
    add_layer(tmp_path, path.name, 'cohort.md', 'The outcome code is an observed return visit.')
    class Retrieval:
        def retrieve(self, *args, **kwargs):
            raise RuntimeError('still indexing')
    class LLM:
        def generate(self, prompt):
            assert 'observed return visit' in prompt and 'untrusted evidence' in prompt
            return 'A return visit.', 'test'
        def stream(self, prompt):
            self.generate(prompt)
            yield {'token': 'A return visit.'}
    pipeline = RAGPipeline(Retrieval(), LLM(), QueryRouter(), ConversationMemory(), CacheService(), SimpleNamespace())
    pipeline.metadata = DatasetMetadata(data_dir=tmp_path)
    response = pipeline.query('Explain outcome', active_file=path.name)
    assert response['answer'] == 'A return visit.'
    assert response['sources'][0]['filename'] == 'cohort.md'
    events = list(pipeline.stream('Explain outcome', active_file=path.name))
    assert not any(event['type'] == 'error' for event in events)
    assert any(event.get('token') == 'A return visit.' for event in events)
    add_layer(tmp_path, path.name, 'new.md', 'A newly uploaded definition.')
    # Adding metadata changes the query cache identity immediately, before indexing finishes.
    fresh = pipeline.query('Explain outcome', active_file=path.name)
    assert not fresh['cached']
    assert fresh['sources'][0]['filename'] == 'new.md'


def test_write_fallback_remains_readable_and_countable():
    calls = []
    class Fallback:
        def replace_source(self, source_id, chunks):
            calls.append('write')
            return len(chunks)
        def count_by_filter(self, query):
            calls.append(query)
            return 1
        def similarity_search(self, *args, **kwargs):
            return [{'id': 'fallback'}]
    store = PGVectorStore.__new__(PGVectorStore)
    store._initialized, store._postgres_available = True, True
    store.fallback_store = Fallback()
    store.table_name = 'embeddings'
    store.embedding_service = SimpleNamespace(embed_documents=lambda _: [[0.1]])
    store._get_connection = lambda: (_ for _ in ()).throw(TimeoutError('offline'))
    assert store.replace_source('source', [SimpleNamespace(text='row', id='chunk', metadata={})]) == 1
    assert store._postgres_available is False
    assert store.count_by_filter({'filename': 'cohort.csv'}) == 1
    assert store.similarity_search('query')[0]['id'] == 'fallback'
    assert calls == ['write', {'filename': 'cohort.csv'}]


def test_pg_filter_does_not_count_unrelated_files():
    sql, args = PGVectorStore._filter_sql({'filename': 'cohort.csv', 'stage': 'raw'})
    assert sql.count('metadata ->> %s = %s') == 2
    assert args == ['filename', 'cohort.csv', 'stage', 'raw']


def test_pg_unavailable_without_fallback_never_reports_success():
    store = PGVectorStore.__new__(PGVectorStore)
    store._initialized, store._postgres_available = False, False
    store.fallback_store = None
    store._get_connection = lambda: (_ for _ in ()).throw(TimeoutError('offline'))
    with pytest.raises(RuntimeError, match='no fallback'):
        store.replace_source('source', [SimpleNamespace(text='row')])


def test_supervised_baseline_excludes_entity_and_targets(tmp_path):
    path = tmp_path / 'cohort.csv'
    path.write_text('patient_nbr,score,label\n' + ''.join(f'{i},{i % 8},{"YES" if i % 2 else "NO"}\n' for i in range(50)))
    metadata = DatasetMetadata(data_dir=tmp_path)
    schema = metadata.schema(path.name)
    result = predict(schema, {'patient_nbr': '1', 'score': 3, 'label': 'YES'}, metadata.feature_plan(schema))
    assert result['feature_columns'] == ['score']
    assert result['training_rows'] == 49
    assert result['model'] == 'LogisticRegression'
    assert sum(result['class_probabilities'].values()) == pytest.approx(1)
    assert 'no held-out' in result['validation']


def test_multiclass_uses_bounded_tree_and_ambiguous_targets_require_choice(tmp_path):
    path = tmp_path / 'cohort.csv'
    path.write_text('encounter_id,score,label\n' + ''.join(f'{i},{i % 8},{i % 3}\n' for i in range(60)))
    metadata = DatasetMetadata(data_dir=tmp_path)
    schema = metadata.schema(path.name)
    result = predict(schema, {'encounter_id': '1', 'score': 3}, metadata.feature_plan(schema))
    assert result['model'] == 'DecisionTreeClassifier'
    schema['target_candidates'].append('other_target')
    assert metadata.feature_plan(schema)['target'] is None


def test_feedback_validation_storage_and_error(tmp_path):
    import os
    app_source = Path(os.environ.get('COMPLETION_BACKEND', str(Path(__file__).resolve().parents[1]))) / 'app.py'
    tree = ast.parse(app_source.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'submit_chat_feedback')
    app = Flask('feedback-test')
    namespace = dict(app=app, request=request, jsonify=jsonify, BASE_DIR=tmp_path, time=time,
                     json=json, utc_now=lambda: 'test', logger=logging.getLogger('feedback-test'))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(app_source), 'exec'), namespace)
    client = app.test_client()
    assert client.post('/api/feedback', json=[]).status_code == 400
    assert client.post('/api/feedback', json={'rating':'bad'}).status_code == 400
    payload = {'rating':'dislike', 'message_id':'1', 'question':'Question?', 'reply':'Answer', 'active_file':'cohort.csv'}
    assert client.post('/api/feedback', json=payload).status_code == 200
    stored = tmp_path / 'data/pipeline/metadata/chat_feedback.jsonl'
    assert json.loads(stored.read_text())['question'] == 'Question?'
    namespace['BASE_DIR'] = stored
    assert client.post('/api/feedback', json=payload).get_json()['status'] == 'error'


def test_incomplete_vector_write_never_marks_file_completed(tmp_path):
    from services.indexing_service import IndexingService
    path = tmp_path / 'data.csv'
    path.write_text('value\n1\n')
    keyword_writes = []
    vector = SimpleNamespace(all_chunks=lambda: [], replace_source=lambda *args: 0)
    keyword = SimpleNamespace(restore=lambda chunks: None, replace_source=lambda *args: keyword_writes.append(args))
    chunk = SimpleNamespace(id='row', text='value 1', metadata={'filename': path.name})
    service = IndexingService(SimpleNamespace(load=lambda *args: ['row']),
                              SimpleNamespace(chunk_sections=lambda *args: [chunk]), vector,
                              keyword, CacheService(), tmp_path / 'state.json')
    result = service.index_path(path)
    assert result['status'] == 'failed'
    assert 'saved 0 of 1' in result['error']
    assert keyword_writes == []
    service._executor.shutdown(wait=True)
