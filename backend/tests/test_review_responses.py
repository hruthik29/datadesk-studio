from pathlib import Path
from types import SimpleNamespace
import pytest
from services.langgraph_orchestrator import LangGraphOrchestrator
from services.sql_agent import SQLAgent
from services.schema_profiler import SchemaProfiler
from services.rag_pipeline import RAGPipeline
from services.dataset_metadata import DatasetMetadata
from services.query_router import QueryRouter
from services.conversation_memory import ConversationMemory
from services.cache_service import CacheService


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / 'admissions.csv'
    path.write_text('encounter_id,patient_nbr,time_in_hospital,num_procedures,readmitted,change\n'
                    '1,11,8,4,<30,Ch\n2,12,9,5,NO,No\n3,11,2,1,>30,Ch\n4,13,10,0,>30,No\n')
    metadata = DatasetMetadata(data_dir=tmp_path)
    class LLM:
        calls = 0
        sql = "SELECT COUNT(*) AS known_outcomes, COUNT(*) FILTER (WHERE readmitted = '<30') AS early_readmissions, 100.0 * COUNT(*) FILTER (WHERE readmitted = '<30') / COUNT(*) AS readmission_rate_percent FROM active_data WHERE time_in_hospital > 7"
        def generate(self, prompt):
            self.calls += 1
            return self.sql, 'test'
    llm = LLM()
    graph = LangGraphOrchestrator(SimpleNamespace(extract_schema=metadata.schema), None,
              SimpleNamespace(retrieve=lambda *args, **kwargs: []), None, llm, data_dir=tmp_path)
    return path, metadata, llm, graph


def test_unknown_requested_column_never_calls_model_or_repair(sample):
    path, _, llm, graph = sample
    llm.sql = 'SELECT AVG(num_procedures) FROM active_data'
    response = graph.execute('What is the average imaginary_score?', active_file=path.name)
    assert llm.calls == 0
    assert 'imaginary_score' in response['answer']
    assert 'Please specify' in response['answer']
    assert response['analytics'] is None


def test_hallucinated_sql_column_is_terminal(sample):
    path, _, llm, graph = sample
    llm.sql = 'SELECT AVG(hallucinated) FROM active_data'
    response = graph.execute('Calculate the average stay', active_file=path.name)
    assert llm.calls == 1
    assert 'hallucinated' in response['answer']


def test_repair_cannot_substitute_another_valid_column(sample):
    path, metadata, llm, graph = sample
    llm.sql = 'SELECT AVG(num_procedures) FROM active_data'
    result = graph._node_sql_healing({'question':'Average hospital stay',
             'sql_query':'SELECT AVG(time_in_hospital) FROM active_data', 'sql_error':'test error',
             'schema_profile':metadata.schema(path.name)})
    assert result['sql_terminal_error']
    assert 'change the requested columns' in result['sql_error']


@pytest.mark.parametrize('question', [
    'What is the observed 30-day readmission rate for encounters with time_in_hospital > 7?',
    'What percentage of encounters were readmitted?',
    'Calculate the proportion of readmissions',
])
def test_rate_questions_route_to_sql(sample, question):
    path, _, _, graph = sample
    assert graph._node_router({'question':question, 'active_file':path.name})['route'] == 'postgres_sql_node'


def test_rate_executes_and_preserves_numeric_precision(sample):
    path, _, _, graph = sample
    response = graph.execute('What is the observed 30-day readmission rate for encounters with time_in_hospital > 7?', active_file=path.name)
    assert response['analytics']['rows'][0] == pytest.approx((3, 1, 100/3))
    assert '33.33' in response['answer']
    assert response['analytics']['rows'][0][2] != 33.33


def test_streaming_overview_precedes_graph_and_retrieval(sample):
    path, _, _, _ = sample
    agent = SQLAgent(lambda _: path, SchemaProfiler(), None, None)
    def forbidden(*args, **kwargs):
        raise AssertionError('Overview must bypass graph and vector retrieval')
    pipeline = RAGPipeline(SimpleNamespace(retrieve=forbidden), None, QueryRouter(), ConversationMemory(), CacheService(), agent,
                           agent_orchestrator=SimpleNamespace(execute=forbidden, langgraph=SimpleNamespace(stream_workflow=forbidden)))
    question = 'What is this file about?'
    response = pipeline.query(question, active_file=path.name)
    events = list(pipeline.stream(question, active_file=path.name))
    assert response['route'] == events[0]['route'] == 'dataset_overview'
    assert response['answer'] == events[0]['token']
    assert 'hospital encounter records' in response['answer']
    assert 'unique patients' in response['answer']


def test_rounded_averages_keep_days_and_exact_api_values(sample):
    path, _, llm, graph = sample
    llm.sql = 'SELECT AVG(time_in_hospital) AS average_time_in_hospital FROM active_data'
    result = graph.execute('Average time_in_hospital', active_file=path.name)
    assert result['analytics']['rows'] == [(7.25,)]
    assert '(days)' in result['answer']
    assert graph._display_value(10.3380572778) == '10.34'
