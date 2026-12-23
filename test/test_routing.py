from types import SimpleNamespace
import datetime
import sqlalchemy as sa
import groundedql.agent as module
from groundedql.routing import fast_path, concerns, grounding
from groundedql.compiler import _typed_value
from groundedql.join_planner import build_link_graph, shortest_join_path

SCHEMA = {"tables": [{"name": "orders", "db_table":"orders", "primary_id": "id", "columns": [
    {"name": "id", "type": "int"}, {"name": "status", "type": "text"}]}]}
PLAN = {"dataset":"orders","select":[{"expr":{"func":"count_distinct","args":[{"col":"orders.id"}]}}]}


def test_fast_path_requires_exact_entity_and_output():
    assert fast_path("How many orders are there?", PLAN, SCHEMA)
    assert not fast_path("How many customers are there?", PLAN, SCHEMA)
    assert not fast_path("How many orders with status paid?", PLAN, SCHEMA)
    assert not fast_path("Average price of orders?", PLAN, SCHEMA)
    assert concerns("How many orders without refunds?", PLAN, SCHEMA)


def test_grounding_boundaries():
    assert grounding("Show US orders", {"orders":{"region":["US","U","UK"]}}) == [["orders","region","US"]]


def test_typed_filters():
    assert _typed_value(sa.column("id", sa.Text), "0012") == "0012"
    assert _typed_value(sa.column("id", sa.Text), 0) == "0"
    assert _typed_value(sa.column("id", sa.Integer), "0002") == 2
    assert _typed_value(sa.column("day", sa.Date), "2025-12-23") == datetime.date(2025,12,23)


def test_parallel_links_prefer_nonmultiplying():
    graph = build_link_graph({"links":[
        {"from_table":"orders","to_table":"users","cardinality":"one_to_many","name":"a"},
        {"from_table":"orders","to_table":"users","cardinality":"many_to_one","name":"b"}]})
    assert shortest_join_path(graph,"orders","users")[0]["name"] == "b"
    assert shortest_join_path(graph,"users","orders")[0]["name"] == "a"


def test_execution_repair(monkeypatch):
    agent = object.__new__(module.QueryAgent)
    agent.schema_path = "mock"
    agent.value_index = {}
    agent.engine = None
    agent.max_plan_retries = 1
    agent.enforce_semantic_lint = True
    agent.intent_planner = SimpleNamespace(_read_schema=lambda:SCHEMA,plan=lambda q: PLAN)
    calls = []
    def repair(q, **kw):
        calls.append(kw["guidance"])
        return dict(PLAN,limit=1)
    agent.planner = SimpleNamespace(plan_with_retry=repair)
    monkeypatch.setattr(module,"validate_query_plan_dict",lambda *a:(None,[]))
    def execute(**kw):
        if "limit" in kw["query_plan"]:
            return {"rows":[{"total":2}]}
        return {"error":{"message":"operator does not exist: sensitive_value"}}
    monkeypatch.setattr(module,"execute_query_plan",execute)
    assert agent._ask_intent("Count orders")["rows"] == [{"total":2}]
    assert "operator does not exist" in calls[0] and "sensitive_value" not in calls[0]


def test_candidate_review():
    from groundedql.routing import choose_candidate
    options = [(1, "{}", {}), (2, '{"limit":1}', {"limit":1})]
    for choice, expected in [(0,0),(-1,-1),(99,1),(False,1)]:
        llm = SimpleNamespace(generate_json=lambda **kw: {"choice":choice,"reason":""})
        assert choose_candidate(llm,"Count orders",options) == expected


def test_reference_grounding():
    from groundedql.intent_grounding import ground_references
    schema = {"tables":[{"name":"company","columns":[{"name":"company_name"}]},
                        {"name":"sector","columns":[{"name":"sector_name"}]}],
              "links":[{"name":"sector_link","from_table":"company","to_table":"sector"}]}
    intent = {"dataset":"companies","output_columns":["companies.name"],
              "filters":[{"column":"companies.sector","op":"=","values":["retail"]}]}
    out = ground_references(intent,schema,{"sector":{"sector_name":["Retail"]}})
    assert out["dataset"] == "company"
    assert out["output_columns"] == ["company.company_name"]
    assert out["filters"] == [{"column":"sector.sector_name","op":"=","values":["Retail"]}]
    assert intent["dataset"] == "companies"


def test_detail_list_keeps_duplicate_rows(tmp_path):
    import yaml
    from groundedql.intent_planner import IntentPlanner
    schema = dict(SCHEMA, version=1, dialect="postgres")
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(schema))
    model = SimpleNamespace(generate_json=lambda **kw: {
        "dataset":"orders","aggregation":"list","output_columns":["status"]})
    planner = IntentPlanner(llm=model,schema_path=str(path),max_intent_retries=0)
    for q, unique in [("List order statuses", False), ("List distinct order statuses",True)]:
        plan = planner.plan(q)
        assert plan["group_by"] == [] and plan["distinct"] == unique
