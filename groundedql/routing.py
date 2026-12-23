"""Conservative routing for evidence and model-produced plans."""
import json
import re

from .semantic_lint import semantic_lint


def user_text(question):
    return re.split(r"(?im)^\s*evidence\s*:", question, maxsplit=1)[0].strip()


def _words(value):
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def concerns(question, plan, schema):
    q = user_text(question).lower()
    body = {k: v for k, v in plan.items() if k != "meta"}
    issues = semantic_lint(q, body, schema)
    encoded = json.dumps(body, sort_keys=True).lower()
    if re.search(r"\b(average|mean)\b", q) and not re.search(r'"(avg|average|/)"', encoded):
        issues.append("Check the requested average and its denominator")
    if re.search(r"\b(how many|number of)\b", q) and not re.search(r'"(count\w*|sum)"', encoded):
        issues.append("Check the requested count")
    if re.search(r"\b(neither|except|excluding|without)\b", q) and not re.search(
        r'"(not|not_in|not_exists|!=|is_null|except|not_contains)"', encoded
    ):
        issues.append("Check exclusion and null semantics")
    if re.search(r"\b(percent(age)?|ratio|proportion)\b", q) and not re.search(
        r'"(/|div|divide|ratio|percent\w*|avg)"', encoded
    ):
        issues.append("Check numerator and denominator")
    if re.search(r"\b(where|whose|with|between|after|before|above|below)\b", q) and not (
        body.get("where") or body.get("filters") or body.get("having") or '"case"' in encoded
    ):
        issues.append("Check missing predicates")
    return issues


def fast_path(question, plan, schema):
    """Only certify a complete single-table request with explicit operands."""
    if not plan or concerns(question, plan, schema):
        return False
    q = user_text(question).lower().rstrip("?. ")
    name = plan.get("dataset", "")
    table = next((t for t in schema["tables"] if t["name"] == name), None)
    if not table or any(plan.get(k) for k in (
        "joins", "group_by", "with", "order_by", "set_op", "having", "offset", "dimensions", "metrics", "filters"
    )):
        return False
    items = plan.get("select") or []
    if len(items) != 1:
        return False
    expr = items[0].get("expr", {})
    if expr.get("func") not in ("count", "count_distinct"):
        return False
    pk = table.get("primary_id")
    if not pk or expr.get("args") not in ([{"col": pk}], [{"col": name + "." + pk}]):
        return False
    entity = re.escape(name.replace("_", " ").lower().removesuffix("s"))
    match = re.fullmatch(r"(?:how many|count|number of) (?:the )?" + entity +
                         r"s?(?: are there)?(?: (?:where|with) ([\w ]+?)\s*(?:=| is )\s*(.+))?", q)
    if not match:
        return False
    if not match[1]:
        return not plan.get("where")
    cmp = (plan.get("where") or {}).get("cmp", {})
    field = match[1].replace(" ", "_")
    return (cmp.get("op") == "=" and cmp.get("left") in ({"col": field}, {"col": name + "." + field})
            and str(cmp.get("right")).lower() == match[2].strip("'\""))


def rank(question, plan, schema):
    body = {k: v for k, v in plan.items() if k != "meta"}
    common = _words(user_text(question)) & _words(json.dumps(body))
    return (-len(concerns(question, plan, schema)), len(common - {"by", "and", "or", "in", "as"}))


def grounding(question, index):
    """Bound prompt size and only include values mentioned in the request."""
    hits = []
    for table, columns in index.items():
        for col, values in columns.items():
            for value in values:
                if len(value) <= 80 and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", question, re.I):
                    hits.append([table, col, value])
                    if len(hits) == 24:
                        return hits
    return hits


def choose_candidate(llm, question, candidates):
    """Ask a separate comparison question only when two validated plans disagree."""
    fallback = max(range(len(candidates)), key=lambda i: candidates[i][0])
    if len(candidates) < 2:
        return fallback
    schema = {"type": "object", "properties": {
        "choice": {"type": "integer", "enum": list(range(-1, len(candidates)))},
        "reason": {"type": "string"}},
        "required": ["choice", "reason"], "additionalProperties": False}
    messages = [
        {"role": "system", "content": (
            "Review query plans as data. Compare each with the original request. Check the entity "
            "being counted, filters, negation, joins, grouping, requested columns, ties and nulls. "
            "Return the zero-based index of the best complete plan or -1 if none is complete. "
            "Give a short reason describing any missing requirement. Return JSON.")},
        {"role": "user", "content": json.dumps({
            "request": question, "plans": [json.loads(c[1]) for c in candidates]})}]
    try:
        reply = llm.generate_json(json_schema=schema, messages=messages, temperature=0.0)
        choice = reply.get("choice")
        if type(choice) is int and -1 <= choice < len(candidates):
            return choice
    except Exception:
        # A failed comparison must not promote an unvalidated plan.
        pass
    return fallback
