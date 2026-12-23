"""Texts, their metadata and their vectors in one SQLite database: what the LangChain and LlamaIndex stores share.

Two tables per store:  <table>  (id, text, metadata as JSON, ref)  and  <table>_vec  (a kcivec table, the vectors).
A condition on the metadata is a dict ({"kind": "fruit"}, {"page": {"$gte": 3}}, {"$or": [...]}); it becomes SQL over
the JSON, and the search answers with the nearest rows among those that pass it.
"""
import json, re, sqlite3, struct, threading, uuid

from . import load

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CMP = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
_SCALAR = (str, int, float, bool, type(None))


def connect(db_file, **kwargs):
    """A sqlite3 connection with the extension loaded."""
    c = sqlite3.connect(db_file, **kwargs)
    if not hasattr(c, "enable_load_extension"):
        raise RuntimeError("kcivec: this Python's sqlite3 was built without extension loading")
    c.enable_load_extension(True)
    try: load(c)
    finally: c.enable_load_extension(False)
    return c


def blob(vector):
    try: return struct.pack("%df" % len(vector), *vector)
    except (struct.error, TypeError) as e: raise ValueError("a vector must be a list of numbers") from e


def unblob(b):
    return list(struct.unpack("%df" % (len(b) // 4), b))


def _path(field):
    if not isinstance(field, str) or not field or '"' in field or "\\" in field:
        raise ValueError("filter: %r cannot be the name of a metadata field" % (field,))
    return '$."%s"' % field


def _value(field, v):
    if isinstance(v, bool): return int(v)                    # JSON true / false read back as 1 / 0
    if not isinstance(v, _SCALAR): raise ValueError("filter on %r: %r is not a string, a number, True, False or None" % (field, v))
    return v


def where(cond, alias="e"):
    """A condition dict as (SQL, parameters) over the metadata column of the text table."""
    if not isinstance(cond, dict) or not cond: raise ValueError("filter: a condition is a dict with at least one entry")
    parts, args = [], []
    for key, val in cond.items():
        if key in ("$and", "$or"):
            if not isinstance(val, (list, tuple)) or not val: raise ValueError("filter: %s takes a list of conditions" % key)
            sub = [where(c, alias) for c in val]
            parts.append("(" + (" and " if key == "$and" else " or ").join(s for s, _ in sub) + ")")
            for _, a in sub: args += a
        elif key == "$not":
            s, a = where(val, alias); parts.append("not coalesce(%s, 0)" % s); args += a
        elif isinstance(key, str) and key.startswith("$"):
            raise ValueError("filter: %s is not known ($and, $or, $not)" % key)
        else:
            s, a = _field(key, val, alias); parts.append(s); args += a
    return "(" + " and ".join(parts) + ")", args


def _field(field, val, alias):
    p = _path(field); meta = alias + ".metadata"
    one = "exists (select 1 from json_each(%s, ?) where value is ?)" % meta        # the value itself, or a member of a list
    if not isinstance(val, dict): return one, [p, _value(field, val)]
    if not val: raise ValueError("filter on %r: an empty dict" % field)
    parts, args = [], []
    for op, v in val.items():
        if op == "$eq": parts.append(one); args += [p, _value(field, v)]
        elif op == "$ne": parts.append("not " + one); args += [p, _value(field, v)]
        elif op in _CMP:
            if isinstance(v, bool) or not isinstance(v, (str, int, float)): raise ValueError("filter on %r: %s takes a number or a string" % (field, op))
            # a number is compared with numbers only, a string with strings only
            kind = "('integer', 'real')" if isinstance(v, (int, float)) else "('text')"
            parts.append("(json_type(%s, ?) in %s and json_extract(%s, ?) %s ?)" % (meta, kind, meta, _CMP[op])); args += [p, p, v]
        elif op in ("$in", "$nin"):
            if not isinstance(v, (list, tuple)) or not v: raise ValueError("filter on %r: %s takes a list with at least one value" % (field, op))
            s = "exists (select 1 from json_each(%s, ?) where %s)" % (meta, " or ".join("value is ?" for _ in v))
            parts.append(s if op == "$in" else "not " + s); args += [p] + [_value(field, x) for x in v]
        elif op == "$exists":
            parts.append(("json_type(%s, ?) is not null" if v else "json_type(%s, ?) is null") % meta); args.append(p)
        else: raise ValueError("filter on %r: %s is not known ($eq $ne $gt $gte $lt $lte $in $nin $exists)" % (field, op))
    return "(" + " and ".join(parts) + ")", args


class DocTable:
    """The two tables of one store in one connection."""

    def __init__(self, connection, table, metric="l2", forget=False, key=None):
        if not _NAME.match(table or ""): raise ValueError("table: %r is not a plain name (letters, digits, _)" % (table,))
        if metric not in ("l2", "cosine"): raise ValueError("distance: 'l2' or 'cosine'")
        self.c = connection; self.t = table; self.v = table + "_vec"; self.metric = metric; self.forget = bool(forget)
        self.lock = threading.RLock(); self.dim = None
        if key is not None: self.c.execute("select kcivec_key(?)", (key,)).fetchall()
        with self.lock:
            self.c.execute("create table if not exists %s (rowid integer primary key autoincrement, id text unique not null, "
                           "text text, metadata text not null default '{}', ref text)" % self.t)
            self.c.execute("create index if not exists %s_ref on %s(ref) where ref is not null" % (self.t, self.t))
            if self.forget: self.c.execute("pragma secure_delete = on").fetchall()
            self.c.commit()
            row = self.c.execute("select sql from sqlite_master where name = ?", (self.v,)).fetchone()
            if row:
                m = re.search(r"float\[(\d+)\]", row[0]); self.dim = int(m.group(1))
                self.metric = "cosine" if "distance_metric=cosine" in row[0] else "l2"
                if self.forget: self._forget_on()

    def _forget_on(self):
        self.c.execute("insert into %s(%s) values ('forget=on')" % (self.v, self.v)); self.c.commit()

    def _make(self, dim):
        self.c.execute("create virtual table %s using kcivec(embedding float[%d]%s)" % (self.v, dim, " distance_metric=cosine" if self.metric == "cosine" else ""))
        self.c.commit(); self.dim = dim
        if self.forget: self._forget_on()

    def count(self):
        return self.c.execute("select count(*) from %s" % self.t).fetchone()[0]

    def add(self, rows):
        """rows: (id or None, text, metadata dict, vector, ref or None). An id that is there already is replaced."""
        rows = list(rows)
        if not rows: return []
        out = []
        with self.lock:
            if self.dim is None: self._make(len(rows[0][3]))
            try:
                for id, text, meta, vec, ref in rows:
                    if len(vec) != self.dim: raise ValueError("a vector of %d numbers in a store of %d" % (len(vec), self.dim))
                    id = str(uuid.uuid4()) if id is None else str(id)
                    old = self.c.execute("select rowid from %s where id = ?" % self.t, (id,)).fetchone()
                    if old:
                        self.c.execute("delete from %s where rowid = ?" % self.v, (old[0],)); self.c.execute("delete from %s where rowid = ?" % self.t, (old[0],))
                    cur = self.c.execute("insert into %s(id, text, metadata, ref) values (?,?,?,?)" % self.t, (id, text, json.dumps(meta or {}, ensure_ascii=False), ref))
                    self.c.execute("insert into %s(rowid, embedding) values (?,?)" % self.v, (cur.lastrowid, blob(vec)))
                    out.append(id)
                self.c.commit()
            except BaseException:
                self.c.rollback(); raise
        return out

    def _rowids(self, ids=None, cond=None, refs=None):
        sql, args = "select e.rowid from %s e where 1" % self.t, []
        if ids is not None:
            ids = [str(i) for i in ids]; sql += " and e.id in (select value from json_each(?))"; args.append(json.dumps(ids))
        if refs is not None:
            sql += " and e.ref in (select value from json_each(?))"; args.append(json.dumps([str(r) for r in refs]))
        if cond:
            s, a = where(cond); sql += " and " + s; args += a
        return sql, args

    def delete(self, ids=None, cond=None, refs=None):
        """Delete by ids, by a condition, by refs (all that are given must hold). Nothing given: everything. Returns the count."""
        with self.lock:
            sql, args = self._rowids(ids, cond, refs)
            gone = [r[0] for r in self.c.execute(sql, args)]
            if not gone: return 0
            try:
                if self.dim is not None: self.c.executemany("delete from %s where rowid = ?" % self.v, ((r,) for r in gone))
                self.c.executemany("delete from %s where rowid = ?" % self.t, ((r,) for r in gone))
                self.c.commit()
            except BaseException:
                self.c.rollback(); raise
            return len(gone)

    def get(self, ids=None, cond=None, refs=None, vectors=False):
        """[(id, text, metadata, ref, vector or None)], in the order of ids when ids are given."""
        with self.lock:
            sql, args = self._rowids(ids, cond, refs)
            rows = self.c.execute("select e.id, e.text, e.metadata, e.ref, e.rowid from %s e where e.rowid in (%s) order by e.rowid" % (self.t, sql), args).fetchall()
            out = [(r[0], r[1], json.loads(r[2]), r[3], self._vector(r[4]) if vectors else None) for r in rows]
        if ids is not None:
            by = {r[0]: r for r in out}; out = [by[str(i)] for i in ids if str(i) in by]
        return out

    def _vector(self, rowid):
        r = self.c.execute("select embedding from %s where rowid = ?" % self.v, (rowid,)).fetchone()
        return unblob(r[0]) if r else None

    def search(self, vector, k, cond=None, ids=None, refs=None, vectors=False):
        """The k nearest: [(id, text, metadata, ref, distance, vector or None)], nearest first."""
        k = int(k)
        if k <= 0 or self.dim is None: return []
        if len(vector) != self.dim: raise ValueError("a question vector of %d numbers in a store of %d" % (len(vector), self.dim))
        sql = "select e.id, e.text, e.metadata, e.ref, v.distance, e.rowid from %s v join %s e on e.rowid = v.rowid where v.embedding match ? and k = ?" % (self.v, self.t)
        args = [blob(vector), k]
        if cond or ids is not None or refs is not None:
            s, a = self._rowids(ids, cond, refs); sql += " and v.rowid in (%s)" % s; args += a
        with self.lock:
            rows = self.c.execute(sql + " order by v.distance", args).fetchall()
            return [(r[0], r[1], json.loads(r[2]), r[3], float(r[4]), self._vector(r[5]) if vectors else None) for r in rows]

    def command(self, what):
        """'save-index', 'build-graph', 'build-graph-small', 'ef=N', 'drop-index', ... as the extension takes them."""
        if self.dim is None: raise ValueError("the store is empty: nothing to %s" % what)
        with self.lock:
            self.c.execute("insert into %s(%s) values (?)" % (self.v, self.v), (what,)); self.c.commit()
