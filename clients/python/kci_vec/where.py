"""kci_vec.where — conditions on the fields you keep beside your texts or vectors.

    from kci_vec.where import matcher
    ok = matcher({"genre": "scifi", "year": {"$gte": 2000, "$lt": 2010}})
    ok({"genre": "scifi", "year": 2004})      # True

A condition is a dict. {"field": value} asks for that value; {"field": {"$op": value, ...}} for a comparison:
$eq $ne  $gt $gte $lt $lte  $in $nin (a list of values)  $contains (a part of a string, or an item of a list)
$exists (True / False). Several fields in one dict must all hold; {"$and": [...]}, {"$or": [...]}, {"$not": {...}}
combine conditions. A field that holds a list matches when one of its items does (tags).
A record without the field matches only $ne, $nin and {"$exists": False}. Values of another kind never match:
1 is not "1", True is not 1. A condition that cannot be read raises ValueError when it is made, not at the first record.

TextIndex.search(where=...) uses this. For a KciVec with your own vectors: keep {id: fields} yourself and pass
filter=ids(fields_by_id, condition).
"""
import numbers

_OPS = ("$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$contains", "$exists")
_MISSING = object()


def _kind(x):
    """'b' bool, 'n' number, 's' string, None for anything else: values are compared within one kind only"""
    if isinstance(x, bool): return "b"
    if isinstance(x, numbers.Real): return "n"
    if isinstance(x, str): return "s"
    return None


def check_value(x, what="a field"):
    """A value that may be kept in a field: a string, a number, True / False, None, or a list of the first three."""
    if x is None or _kind(x): return
    if isinstance(x, (list, tuple)) and all(_kind(y) for y in x): return
    raise ValueError(f"{what}: a value must be a string, a number, True / False, None or a list of those, not {x!r}")


def check_fields(rec, what="fields"):
    if not isinstance(rec, dict): raise ValueError(f"{what}: the fields of one record must be a dict such as {{'genre': 'scifi'}}, not {rec!r}")
    for key, x in rec.items():
        if not isinstance(key, str) or not key or key.startswith("$"):
            raise ValueError(f"{what}: a field name must be a string that does not start with $, not {key!r}")
        check_value(x, f"{what}, field {key!r}")


def _items(x):
    return x if isinstance(x, (list, tuple)) else (x,)


def _same(x, v):
    return any(_kind(y) == _kind(v) and y == v for y in _items(x))


def _order(op):
    cmp = {"$gt": lambda a, b: a > b, "$gte": lambda a, b: a >= b, "$lt": lambda a, b: a < b, "$lte": lambda a, b: a <= b}[op]
    return lambda x, v: any(_kind(y) == _kind(v) and cmp(y, v) for y in _items(x))


def _one(field, op, v):
    """one comparison on one field -> function(record) -> bool"""
    if op not in _OPS:
        raise ValueError(f"where: {op!r} is not known (field {field!r}); the comparisons are {', '.join(_OPS)}")
    if op in ("$eq", "$ne"):
        if _kind(v) is None: raise ValueError(f"where: {field!r} {op} needs a string, a number or True / False, not {v!r}")
        if op == "$eq": return lambda m: (x := m.get(field, _MISSING)) is not _MISSING and x is not None and _same(x, v)
        return lambda m: not ((x := m.get(field, _MISSING)) is not _MISSING and x is not None and _same(x, v))
    if op in ("$gt", "$gte", "$lt", "$lte"):
        if _kind(v) not in ("n", "s"): raise ValueError(f"where: {field!r} {op} needs a number or a string, not {v!r}")
        f = _order(op)
        return lambda m: (x := m.get(field, _MISSING)) is not _MISSING and x is not None and f(x, v)
    if op in ("$in", "$nin"):
        if not isinstance(v, (list, tuple, set, frozenset)) or any(_kind(y) is None for y in v):
            raise ValueError(f"where: {field!r} {op} needs a list of strings, numbers or True / False, not {v!r}")
        vs = list(v)
        hit = lambda m: (x := m.get(field, _MISSING)) is not _MISSING and x is not None and any(_same(x, y) for y in vs)
        return hit if op == "$in" else (lambda m: not hit(m))
    if op == "$contains":
        if _kind(v) is None: raise ValueError(f"where: {field!r} $contains needs a string, a number or True / False, not {v!r}")
        def has(m):
            x = m.get(field, _MISSING)
            if x is _MISSING or x is None: return False
            if isinstance(x, str): return isinstance(v, str) and v in x
            return _same(x, v) if isinstance(x, (list, tuple)) else False
        return has
    if not isinstance(v, bool): raise ValueError(f"where: {field!r} $exists needs True or False, not {v!r}")
    return lambda m: (m.get(field, _MISSING) is not _MISSING and m.get(field) is not None) == v


def _walk(cond, parts, names):
    if not isinstance(cond, dict) or not cond:
        raise ValueError(f"where: a condition must be a dict such as {{'genre': 'scifi'}}, not {cond!r}")
    for key, v in cond.items():
        if not isinstance(key, str):
            raise ValueError(f"where: a field name must be a string, not {key!r}")
        if key in ("$and", "$or"):
            if not isinstance(v, (list, tuple)) or not v:
                raise ValueError(f"where: {key} needs a list of conditions, not {v!r}")
            subs = [_compile(c, names) for c in v]
            parts.append((lambda m, subs=subs: all(s(m) for s in subs)) if key == "$and" else (lambda m, subs=subs: any(s(m) for s in subs)))
        elif key == "$not":
            sub = _compile(v, names); parts.append(lambda m, sub=sub: not sub(m))
        elif key.startswith("$"):
            raise ValueError(f"where: {key!r} cannot stand here; a comparison goes inside a field: {{'year': {{{key!r}: ...}}}}"
                             if key in _OPS else f"where: {key!r} is not known ($and, $or, $not combine conditions)")
        elif isinstance(v, dict):
            if not v: raise ValueError(f"where: field {key!r} has an empty comparison")
            for op, x in v.items():
                parts.append(_one(key, op, x))
                if op != "$exists": names.add(key)
        else:
            if v is None: raise ValueError(f"where: to ask for records without {key!r} write {{{key!r}: {{'$exists': False}}}}")
            parts.append(_one(key, "$eq", v)); names.add(key)


def _compile(cond, names):
    parts = []
    _walk(cond, parts, names)
    return parts[0] if len(parts) == 1 else (lambda m: all(p(m) for p in parts))


def eq_terms(cond):
    """[(field, [values])] for the fields a condition pins to a value or to one of a list, at its top level. Every
    record that passes the condition has, for each of them, one of the values: a quick first cut for who keeps an
    index of field values (TextIndex)."""
    out = []
    if isinstance(cond, dict):
        for key, v in cond.items():
            if not isinstance(key, str) or key.startswith("$"): continue
            if not isinstance(v, dict): out.append((key, [v]))
            elif "$eq" in v: out.append((key, [v["$eq"]]))
            elif "$in" in v and isinstance(v["$in"], (list, tuple, set, frozenset)): out.append((key, list(v["$in"])))
    return out


def range_terms(cond):
    """[(field, {"$gt" / "$gte" / "$lt" / "$lte": bound})] for the fields a condition bounds at its top level (a second
    quick cut, for who keeps the values of a field in order)."""
    out = []
    if isinstance(cond, dict):
        for key, v in cond.items():
            if isinstance(key, str) and not key.startswith("$") and isinstance(v, dict):
                b = {op: x for op, x in v.items() if op in ("$gt", "$gte", "$lt", "$lte")}
                if b and len({_kind(x) for x in b.values()}) == 1 and _kind(next(iter(b.values()))) in ("n", "s"): out.append((key, b))
    return out


def value_key(field, x):
    """the key under which a value is filed: kinds apart (True is not 1), 2004 and 2004.0 together"""
    return (field, _kind(x), x)


def matcher(cond):
    """The condition as a function: matcher(cond)(record) -> True / False. record: a dict of fields."""
    return _compile(cond, set())


def fields_of(cond):
    """The field names a condition compares (those only asked for with $exists are left out)."""
    names = set(); _compile(cond, names); return names


def ids(fields_by_id, cond):
    """The ids whose fields pass the condition, for filter= of a search. fields_by_id: {id: {field: value}}.
    A field name that no record has raises ValueError (a mistyped name would otherwise answer nothing, silently)."""
    ok = _compile(cond, names := set())
    known = set()
    for rec in fields_by_id.values(): known.update(rec)
    unknown(names, known)
    return [i for i, rec in fields_by_id.items() if ok(rec)]


def unknown(names, known):
    bad = sorted(n for n in names if n not in known)
    if bad:
        some = sorted(known)
        raise ValueError(f"where: no record has the field {bad[0]!r}" + (f" (nor {', '.join(repr(b) for b in bad[1:])})" if len(bad) > 1 else "")
                         + ("; the fields are " + ", ".join(repr(s) for s in some[:20]) + (" ..." if len(some) > 20 else "") if some else "; no record has any field"))
