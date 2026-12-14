from pathlib import Path
from types import SimpleNamespace

import pytest
from services.langgraph_orchestrator import LangGraphOrchestrator
from services.predictive_engine import PredictiveEngine
from services.dataset_metadata import DatasetMetadata
from services.cohort_readmission import analyze_cohort


@pytest.fixture
def fixture_graph(tmp_path):
    path = tmp_path / 'admissions.csv'
    path.write_text('patient_nbr,num_procedures,time_in_hospital,readmitted\n'
                    '1,4,8,<30\n2,2,9,>30\n3,5,3,NO\n4,6,10,NO\n5,7,11,?\n6,1,2,NO\n7,4,12,\n')
    metadata = DatasetMetadata(data_dir=tmp_path)
    class LLM:
        prompts = []
        sql = 'SELECT COUNT(*) AS encounter_count, AVG(time_in_hospital) AS average_stay FROM active_data WHERE num_procedures > 3 AND time_in_hospital > 7'
        def generate(self, prompt):
            self.prompts.append(prompt)
            if 'Select the requested cohort' in prompt:
                return 'SELECT * FROM active_data WHERE num_procedures > 3 AND time_in_hospital > 7', 'fake'
            return self.sql, 'fake'
    llm = LLM()
    graph = LangGraphOrchestrator(SimpleNamespace(extract_schema=metadata.schema), None,
        SimpleNamespace(retrieve=lambda *args, **kwargs: []), PredictiveEngine([tmp_path]), llm,
        entity_resolver=SimpleNamespace(build_entity_360=lambda *args, **kwargs: None), data_dir=tmp_path)
    return graph, llm, path, metadata.schema(path.name)


@pytest.mark.parametrize('question,expected', [
    ('Average time_in_hospital grouped by readmitted', 'postgres_sql_node'),
    ('How many encounters have procedures > 3 and time_in_hospital > 7?', 'postgres_sql_node'),
    ('Count patients grouped by risk', 'postgres_sql_node'),
    ('Average readmission risk by procedure count', 'postgres_sql_node'),
    ('Explain the readmitted field', 'pgvector_node'),
    ('Predict readmission risk for encounters with time_in_hospital > 7', 'predictive_engine_node'),
])
def test_routing_priority(fixture_graph, question, expected):
    graph, _, path, _ = fixture_graph
    assert graph._node_router({'question': question, 'active_file': path.name})['route'] == expected


def test_generated_sql_uses_all_filters_and_computes_average(fixture_graph):
    graph, llm, path, schema = fixture_graph
    result = graph.execute('Average stay and count where procedures > 3 and time_in_hospital > 7', active_file=path.name)
    assert result['route'] == 'analytics'
    assert result['analytics']['rows'] == [(4, 10.25)]
    assert 'Verified columns and types' in llm.prompts[0]
    assert 'num_procedures' in llm.prompts[0]


@pytest.mark.parametrize('sql', ['DELETE FROM active_data', 'SELECT AVG(invented_column) FROM active_data', "SELECT * FROM read_csv_auto('secret.csv')"])
def test_generated_and_healed_sql_are_validated(fixture_graph, sql):
    graph, _, path, schema = fixture_graph
    result = graph._node_postgres_sql({'question':'count', 'active_file':path.name, 'sql_query':sql, 'schema_profile':schema})
    assert result['sql_error']
    assert result['analytics'] is None
    assert path.exists()


def test_generation_failure_never_substitutes_total_count(fixture_graph):
    graph, llm, path, schema = fixture_graph
    llm.generate = lambda prompt: (_ for _ in ()).throw(RuntimeError('model offline'))
    result = graph._node_postgres_sql({'question':'average with filters', 'active_file':path.name})
    assert 'model offline' in result['sql_error']
    assert result['sql_query'] is None


def test_cohort_graph_preserves_filter_and_uses_known_outcomes(fixture_graph):
    graph, _, path, _ = fixture_graph
    result = graph.execute('Predict readmission risk where procedures > 3 and time_in_hospital > 7', active_file=path.name)
    cohort = result['data']['prediction']
    assert result['route'] == 'predictive_agent'
    assert cohort['cohort_size'] == 4
    assert cohort['known_outcomes'] == 2
    assert cohort['readmitted_count'] == 1
    assert cohort['observed_rate'] == pytest.approx(.5)
    assert cohort['baseline_rate'] == pytest.approx(.4)
    assert cohort['risk_tier'] == 'Higher observed rate'
    assert 'historical encounter rates' in result['answer']
    assert 'probability' not in cohort


def test_empty_cohort_does_not_expand_to_whole_file(fixture_graph):
    _, _, _, schema = fixture_graph
    result = analyze_cohort(schema, 'SELECT * FROM active_data WHERE time_in_hospital > 1000')
    assert result['cohort_size'] == 0
    assert result['observed_rate'] is None
    assert result['risk_tier'] == 'Unavailable'


def test_unknown_outcomes_and_thirty_day_denominator(fixture_graph):
    _, _, _, schema = fixture_graph
    unknown = analyze_cohort(schema, "SELECT * FROM active_data WHERE readmitted = '?'")
    assert unknown['observed_rate'] is None
    result = analyze_cohort(schema, 'SELECT * FROM active_data', 'risk of 30-day readmission')
    assert result['observed_rate'] == pytest.approx(.2)
    assert result['known_outcomes'] == 5


@pytest.mark.parametrize('selection', ['SELECT * FROM active_data LIMIT 1', 'SELECT * FROM active_data GROUP BY ALL', 'SELECT * FROM active_data WHERE patient_nbr IN (SELECT patient_nbr FROM active_data)'])
def test_cohort_rejects_biased_or_nested_selections(fixture_graph, selection):
    _, _, _, schema = fixture_graph
    with pytest.raises(ValueError):
        analyze_cohort(schema, selection)


@pytest.mark.parametrize('value,expected', [(None,'not available'), ('?', 'not available'), ('138.5', '138.5 mg/dL'), (0, '0 mg/dL'), (float('nan'), 'not available')])
def test_patient_lab_casting_has_no_invented_default(value, expected):
    engine = PredictiveEngine()
    result = engine._generate_clinical_summary('1', 'test', .1, [], [], {'fasting_glucose':value}, {})
    assert expected in result
    assert '138 mg/dL' not in result


def test_sql_failure_exhaustion_reports_failure_instead_of_unrelated_retrieval(fixture_graph):
    graph, llm, path, _ = fixture_graph
    llm.sql = 'SELECT AVG(nonexistent) FROM active_data'
    result = graph.execute('Average time_in_hospital', active_file=path.name)
    assert 'could not safely execute' in result['answer']
    assert result['analytics'] is None
