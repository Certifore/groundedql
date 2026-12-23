"""Correct unambiguous inflections and column aliases from a model."""
from copy import deepcopy
from .join_planner import build_link_graph, shortest_join_path


def _forms(word):
    word = word.casefold()
    return {word, word + "s", word + "es", *([word[:-1]+"ies"] if word.endswith("y") else [])}


def ground_references(intent, schema, index):
    tables = {t["name"]:{c["name"] for c in t.get("columns", [])} for t in schema["tables"]}
    original = intent.get("dataset")
    if not isinstance(original, str) or not original:
        return intent
    ds = original
    if ds not in tables:
        matches = [name for name in tables if original.casefold() in _forms(name)
                   or name.casefold() in _forms(original)]
        if len(matches) != 1:
            return intent
        ds = matches[0]
    graph = build_link_graph(schema)
    reachable = {t for t in tables if shortest_join_path(graph, ds, t) is not None}

    def resolve(ref, values=()):
        if not isinstance(ref, str):
            return ref
        owner, _, col = ref.rpartition(".")
        owner = ds if owner in ("", original) else owner
        if col in tables.get(owner, set()):
            return (owner + "." + col) if "." in ref else col
        if col == "name" and owner + "_name" in tables.get(owner, set()):
            return owner+"."+owner+"_name"
        hits = []
        for t in reachable:
            for c in tables[t]:
                if c == col:
                    hits.append(t+"."+c)
        if len(hits) == 1:
            return hits[0]
        if values and all(isinstance(v, str) and len(v) > 1 for v in values):
            candidates = []
            for t in reachable:
                for c, options in (index or {}).get(t,{}).items():
                    if c not in tables[t] or col not in (t,c,t+"_name"):
                        continue
                    known = {str(x).casefold() for x in options}
                    if all(v.casefold() in known for v in values):
                        candidates.append(t+"."+c)
            if len(candidates) == 1:
                return candidates[0]
        return ref

    out = deepcopy(intent)
    out["dataset"] = ds
    for key in ("aggregation_field", "sort_column"):
        if key in out:
            out[key] = resolve(out[key])
    for key in ("output_columns", "group_by"):
        if isinstance(out.get(key), list):
            out[key] = [resolve(v) for v in out[key]]
    for cond in out.get("filters") or []:
        if not isinstance(cond,dict) or not cond.get("column"):
            continue
        ref = resolve(cond["column"],cond.get("values"))
        cond["column"] = ref
        t, _, c = ref.rpartition(".")
        options = (index or {}).get(t or ds,{}).get(c, [])
        if options and cond.get("values") and cond.get("op") in ("=", "!=", "in", "not_in", None):
            for i,v in enumerate(cond["values"]):
                if isinstance(v,str):
                    exact = [o for o in options if str(o).casefold() == v.casefold()]
                    if len(exact) == 1:
                        cond["values"][i] = exact[0]
    return out
