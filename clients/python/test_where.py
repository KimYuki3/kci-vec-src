"""Fields beside the texts and conditions on them: kci_vec.where, TextIndex.add(fields=), search(where=). Toy
models, no torch.

    KCI_VEC_LIB=... KCI_SPARSE_LIB=... python test_where.py"""
import os, shutil, sys, tempfile, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kci_vec import KciVec
from kci_vec.where import matcher, ids as where_ids, fields_of
from kci_vec.text import TextIndex

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += not ok


def refused(fn, what, word=None, exc=ValueError):
    try:
        fn(); check(False, what + " (was not refused)")
    except exc as e:
        check(word is None or word in str(e), what + ("" if word is None or word in str(e) else f" (message: {e})"))


# ---- the conditions by themselves
r = {"genre": "scifi", "year": 2004, "tags": ["space", "robot"], "draft": False, "price": 9.5, "note": None}
T = lambda c: matcher(c)(r)
check(T({"genre": "scifi"}) and not T({"genre": "sci"}) and not T({"genre": "SCIFI"}), "a field equals a value")
check(T({"genre": "scifi", "year": 2004}) and not T({"genre": "scifi", "year": 2005}), "several fields must all hold")
check(T({"year": {"$gte": 2000, "$lt": 2010}}) and not T({"year": {"$gt": 2004}}) and T({"year": {"$lte": 2004}}) and T({"price": {"$gt": 9}}), "comparisons, a range")
check(T({"genre": {"$gte": "s"}}) and not T({"genre": {"$lt": "s"}}), "strings compare as strings")
check(T({"genre": {"$in": ["drama", "scifi"]}}) and not T({"genre": {"$in": ["drama"]}}) and T({"genre": {"$nin": ["drama"]}}) and not T({"genre": {"$nin": ["scifi"]}}), "$in, $nin")
check(T({"genre": {"$ne": "drama"}}) and not T({"genre": {"$ne": "scifi"}}), "$ne")
check(T({"tags": "robot"}) and not T({"tags": "cat"}) and T({"tags": {"$in": ["cat", "space"]}}) and T({"tags": {"$contains": "space"}}), "a list field matches by any of its items")
check(T({"genre": {"$contains": "cif"}}) and not T({"genre": {"$contains": "x"}}) and not T({"year": {"$contains": "2"}}), "$contains: a part of a string")
check(T({"$or": [{"genre": "drama"}, {"year": 2004}]}) and not T({"$or": [{"genre": "drama"}, {"year": 1}]})
      and T({"$and": [{"genre": "scifi"}, {"$not": {"draft": True}}]}) and not T({"$not": {"genre": "scifi"}}), "$or, $and, $not")
check(not T({"owner": "x"}) and T({"owner": {"$ne": "x"}}) and T({"owner": {"$nin": ["x"]}}) and not T({"owner": {"$gt": 0}})
      and T({"owner": {"$exists": False}}) and T({"genre": {"$exists": True}}) and not T({"note": {"$exists": True}}), "a record without the field: only $ne, $nin, $exists False")
check(not T({"year": "2004"}) and not T({"draft": 0}) and T({"draft": False}) and not T({"year": True}) and not T({"year": {"$gt": "1"}}), "another kind never matches: 2004 is not '2004', False is not 0")
check(T({"year": 2004.0}) and T({"price": {"$lte": 9.5}}), "whole numbers and fractions compare")
check(fields_of({"a": 1, "$or": [{"b": {"$gt": 1}}, {"c": {"$exists": True}}]}) == {"a", "b"}, "fields_of")
refused(lambda: matcher({}), "an empty condition is refused")
refused(lambda: matcher("genre = scifi"), "a string is refused", "dict")
refused(lambda: matcher({"year": {"$between": [1, 2]}}), "an unknown comparison is refused, with the list", "$gte")
refused(lambda: matcher({"$gt": 3}), "a comparison outside a field is refused", "inside a field")
refused(lambda: matcher({"$xor": [{"a": 1}]}), "an unknown combiner is refused", "$and")
refused(lambda: matcher({"year": {"$in": 2004}}), "$in without a list is refused", "list")
refused(lambda: matcher({"year": {"$gt": [1]}}), "$gt with a list is refused")
refused(lambda: matcher({"year": None}), "None as a value points to $exists", "$exists")
refused(lambda: matcher({"$or": []}), "$or without conditions is refused")
refused(lambda: matcher({"a": {"$exists": 1}}), "$exists needs True / False")

# ---- with a KciVec of your own vectors: ids()
rng = np.random.default_rng(3)
X = rng.standard_normal((500, 16)).astype(np.float32)
mine = {i: {"shelf": "abc"[i % 3], "n": i} for i in range(500)}
v = KciVec(16); v.add_many(np.arange(500), X); v.build()
got = v.search(X[7], k=5, filter=where_ids(mine, {"shelf": "b", "n": {"$lt": 100}}))
check(len(got) == 5 and got[0][0] == 7 and all(i % 3 == 1 and i < 100 for i, _ in got), "KciVec: filter=ids(fields, condition)")
refused(lambda: where_ids(mine, {"shelv": "b"}), "ids(): a field name no record has is refused, with the names", "'shelf'")
v.close()

# ---- TextIndex
DIM, VOC = 32, 3000
def words(t): return t.lower().replace(".", " ").replace("?", " ").split()
def dense(texts, is_query):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in words(t): out[i] += np.random.default_rng(zlib.crc32(w.encode())).standard_normal(DIM).astype(np.float32)
        n = np.linalg.norm(out[i])
        if n > 0: out[i] /= n
        else: out[i, 0] = 1.0
    return out
def sparse(texts, is_query):
    rows = []
    for t in texts:
        c = {}
        for w in words(t): c[zlib.crc32(w.encode()) % VOC] = c.get(zlib.crc32(w.encode()) % VOC, 0) + 1.0
        ks = sorted(c); rows.append((np.array(ks, dtype=np.uint32), np.array([c[k] for k in ks], dtype=np.float32)))
    return rows
def new(): return TextIndex(dense=dense, sparse=sparse, sparse_dim=VOC, lang="toy", verbose=False)

topics = ["paid leave days holiday", "expense report receipt travel", "password reset login account", "server backup restore disk"]
texts = [f"{topics[i % 4]} note {i} filler{i % 13}" for i in range(400)]
flds = [{"dept": ["hr", "finance", "it", "it"][i % 4], "year": 2000 + i % 25, "tags": ["t%d" % (i % 3), "all"]} if i % 10 else None for i in range(400)]
ix = new()
ix.add(texts, fields=flds)
h = ix.search("server backup restore", k=5, where={"dept": "it"})
check(len(h) == 5 and all(x.fields["dept"] == "it" for x in h) and all(x.id % 4 == 3 for x in h), "where: a field equals a value; hits carry their fields")
h = ix.search("server backup restore", k=50, where={"dept": "hr", "year": {"$gte": 2020}})
want = {i for i in range(400) if i % 10 and i % 4 == 0 and 2000 + i % 25 >= 2020}
check({x.id for x in h} == want and len(want) > 3, f"where finds every text that passes when they are few ({len(want)})")
h = ix.search("password reset", k=5, where={"$or": [{"tags": "t1"}, {"year": 2001}]})
check(len(h) == 5 and all("t1" in x.fields["tags"] or x.fields["year"] == 2001 for x in h), "where: $or, a list field")
h = ix.search("password reset", k=5, where={"dept": "it"}, filter=lambda i: i < 100)
check(len(h) == 5 and all(x.id < 100 and x.fields["dept"] == "it" for x in h), "where and a function filter together")
h = ix.search("password reset", k=5, where={"dept": "it"}, filter={2, 3, 4, 6, 7, 10})
check({x.id for x in h} == {2, 3, 6, 7}, "where and a set filter together")
h = ix.search("paid leave", k=5, where={"dept": {"$exists": False}})
check(len(h) == 5 and all(x.id % 10 == 0 and x.fields == {} for x in h), "texts without fields: $exists False, hit.fields is {}")
check(ix.search("paid leave", k=5, where={"dept": "nobody"}) == [], "a value nobody has: no answer")
refused(lambda: ix.search("paid leave", where={"dpet": "it"}), "a mistyped field name is refused, with the names", "'dept'")
refused(lambda: ix.search("paid leave", where={"dept": {"$like": "i%"}}), "an unknown comparison is refused")
h0 = ix.search("paid leave", k=3)
i0, s0, t0, dr, sr, span = h0[0]
check(len(h0[0]) == 6 and h0[0].fields == (flds[i0] or {}), "a hit is still a tuple of 6; fields ride beside it")
c = ix.candidates("server backup", where={"dept": "finance"})
check(c and all(flds[x.id]["dept"] == "finance" for x in c), "candidates(where=)")
h = ix.search("server backup", k=3, where={"dept": "it"}, rerank=lambda q, ts: [len(t) for t in ts])
check(len(h) == 3 and all(x.fields.get("dept") == "it" for x in h), "where with rerank=")
# changing fields, deleting
ix.set_fields(0, {"dept": "legal"})
check([x.id for x in ix.search("paid leave", k=3, where={"dept": "legal"})] == [0], "set_fields: found by the new value at once")
ix.set_fields(0, None)
check(ix.search("paid leave", where={"dept": "legal"}) == [] and ix.fields.get(0) is None, "set_fields(id, None) takes them away")
ix.set_fields(1, {"dept": "hr", "only_here": 1}); ix.set_fields(1, {"dept": "hr"})
refused(lambda: ix.search("x", where={"only_here": 1}), "a field no text has any more is unknown again", "only_here")
refused(lambda: ix.set_fields(99999, {"a": 1}), "set_fields of an id that is not there", exc=KeyError)
ix.delete(3)
check(3 not in ix.fields and all(x.id != 3 for x in ix.search("server backup", k=50, where={"dept": "it"})), "delete takes the fields along")
refused(lambda: ix.add(["x"], fields=[{"a": {"b": 1}}]), "a nested value is refused")
refused(lambda: ix.add(["x"], fields=[{"$a": 1}]), "a field name starting with $ is refused")
refused(lambda: ix.add(["x", "y"], fields=[{"a": 1}]), "one dict per text")
check(len(ix) == 399, "the refused add() calls added nothing")
new_id = ix.add("server backup tape rotation", fields={"dept": "ops"})[0]
check([x.id for x in ix.search("tape rotation", k=3, where={"dept": "ops"})] == [new_id], "add after the build, one text with one dict")
# replace=True
refused(lambda: ix.add(["again"], ids=[5]), "add of an id that is there is refused and names replace=True", "replace=True")
n0 = len(ix)
ix.add(["quarterly tax filing deadline reminder", "server backup tape vault offsite"], ids=[5, 777], fields=[{"dept": "tax"}, None], replace=True)
h = ix.search("tax filing deadline", k=3)
check(len(ix) == n0 + 1 and h[0].id == 5 and h[0].text.startswith("quarterly") and h[0].fields == {"dept": "tax"}, "replace=True: the new text and fields are found under the old id")
check(all(x.id != 5 for x in ix.search(texts[5], k=5, where={"dept": {"$in": ["finance", "hr", "it"]}})) and ix.texts[5].startswith("quarterly"), "the old text and its fields are gone")
refused(lambda: ix.add(["a", "b"], ids=[6, 6], replace=True), "replace=True: the same id twice in one call is still refused")
refused(lambda: ix.add(["x"], ids=[7], fields=[{"$bad": 1}], replace=True), "replace=True: a refused add leaves the old text")
check(ix.texts[7] == texts[7] and 7 in ix.fields, "... it is still there")
# the quick paths (who has which value, remembered conditions) against reading every record, while the index changes
import random
rnd = random.Random(4)
def rand_cond(depth=0):
    c = {}
    for _ in range(rnd.randint(1, 2)):
        f = rnd.choice(["dept", "year", "tags", "flag", "none"])
        v = {"dept": rnd.choice(["hr", "it", "finance", "tax", "zz"]), "year": rnd.choice([2001, 2004.0, 2020, 1990]), "tags": rnd.choice(["t0", "t1", "all", "x"]),
             "flag": rnd.choice([True, False]), "none": 1}[f]
        how = rnd.randint(0, 6)
        if f == "none": c[f] = {"$exists": rnd.choice([True, False])} if how < 4 else {"$ne": 1}
        elif how == 0: c[f] = v
        elif how == 1: c[f] = {"$in": [v, rnd.choice(["it", 2004, "t2", True])]}
        elif how == 2: c[f] = {"$ne": v}
        elif how == 3 and not isinstance(v, bool): c[f] = {"$gte": v}
        elif how == 4: c[f] = {"$eq": v}
        elif how == 5: c[f] = {"$nin": [v]}
        else: c[f] = {"$exists": True}
    if depth == 0 and rnd.random() < 0.3: c[rnd.choice(["$or", "$and"])] = [rand_cond(1), rand_cond(1)]
    if depth == 0 and rnd.random() < 0.15: c = {"$not": c}
    return c
ix.set_fields(8, {"dept": "it", "flag": True, "year": 2004}); ix.set_fields(9, {"flag": False, "tags": ["t1"]})
bad = 0; tried = 0
for step in range(300):
    if step % 25 == 5: ix.set_fields(rnd.choice(sorted(ix._ids)), rnd.choice([None, {"dept": "zz", "year": 1990}, {"tags": ["x", "t0"], "flag": True}]))
    if step % 40 == 7: ix.delete(rnd.choice(sorted(ix._ids)))
    if step % 50 == 9: ix.add([f"extra text {step}"], fields=[rnd.choice([None, {"dept": "tax", "year": 2020.0}])])
    c = rand_cond()
    want = sorted(d for d in ix._ids if matcher(c)(ix.fields.get(d, {})))
    for again in range(2):                      # the second time comes from the remembered ids
        try: got = sorted(int(x) for x in ix._where(None, c))
        except ValueError: got = want               # a field nobody has (any more): refused, as it should be
        tried += 1; bad += got != want
check(bad == 0 and tried == 600, f"300 random conditions while texts and fields change: the same ids as reading every record ({tried - bad}/{tried})")

# ranges: a field of one kind is answered from its values in order; mixed kinds, lists and huge whole numbers by reading
rg = new(); rg.add([f"range text {i}" for i in range(60)],
                   fields=[{"n": i, "day": "2026-%02d-%02d" % (1 + i % 12, 1 + i % 28), "mix": i if i % 2 else str(i), "big": 2 ** 60 + i, "lst": [i, i + 100]} for i in range(60)])
ids_of = lambda c: sorted(int(x) for x in rg._where(None, c))
brute = lambda c: sorted(d for d in rg._ids if matcher(c)(rg.fields.get(d, {})))
allok = True
for c in ({"n": {"$gte": 10, "$lt": 20}}, {"n": {"$gt": 58}}, {"n": {"$lte": 0}}, {"n": {"$gt": 59}}, {"n": {"$gte": 10.5, "$lte": 11.5}}, {"n": {"$gt": "a"}},
          {"day": {"$gte": "2026-03-01", "$lt": "2026-04-01"}}, {"day": {"$gt": "2027"}}, {"mix": {"$gte": 30}}, {"mix": {"$lt": "3"}},
          {"big": {"$gte": 2 ** 60 + 30}}, {"big": {"$gt": 2 ** 60 + 58, "$lte": 2 ** 60 + 59}}, {"lst": {"$gte": 150}}, {"n": {"$gte": 50}, "day": {"$lt": "2026-06"}},
          {"n": {"$gte": float("inf")}}, {"n": {"$lt": float("nan")}}):
    if ids_of(c) != brute(c): allok = False; print("  differs:", c, ids_of(c), brute(c))
check(allok and ids_of({"n": {"$gte": 10, "$lt": 20}}) == list(range(10, 20)), "ranges on numbers, dates as strings, mixed kinds, lists, 2**60: the same ids as reading every record")
late = new(); late.add([f"late {i}" for i in range(200)], fields=[{"v": i if i < 150 else 2 ** 60 + i} for i in range(200)])
check(sorted(int(x) for x in late._where(None, {"v": {"$gt": 2 ** 60 + 197}})) == [198, 199] and len(late._where(None, {"v": {"$lt": 10}})) == 10,
      "huge whole numbers that come late in a field are still compared exactly")
rg.set_fields(3, {"n": 15.5}); rg.delete(12)
check(ids_of({"n": {"$gte": 10, "$lt": 20}}) == [3, 10, 11, 13, 14, 15, 16, 17, 18, 19], "a range after set_fields and delete")

sx = new()
got = sx.add(["red apples in the market", "green tea from the hills", "a ship crossing the sea", "apples baked in a pie"],
             ids=["doc/apple.txt", "V27N04-02", "海の話", "pie"], fields=[{"kind": "fruit"}, {"kind": "drink"}, None, {"kind": "fruit"}])
check(got == ["doc/apple.txt", "V27N04-02", "海の話", "pie"] and len(sx) == 4 and sorted(sx.ids()) == sorted(got), "add with string ids returns them; ids() lists them")
h = sx.search("apples", k=2)
check(sorted(x.id for x in h) == ["doc/apple.txt", "pie"] and h[0].fields == {"kind": "fruit"} and isinstance(h[0].text, str), "the answers carry the string ids and the fields")
check([x.id for x in sx.search("apples", k=4, filter=["pie", "nobody"])] == ["pie"], "filter= as a list of string ids (an id nobody has matches nothing)")
check([x.id for x in sx.search("apples", k=4, filter=lambda d: d.startswith("doc/"))] == ["doc/apple.txt"], "filter= as a function gets the string id")
check(sorted(x.id for x in sx.search("apples tea ship", k=4, where={"kind": "fruit"})) == ["doc/apple.txt", "pie"], "where= with string ids")
check(sorted(c.id for c in sx.candidates("apples")) [:1] != [0] and all(isinstance(c.id, str) for c in sx.candidates("apples tea")), "candidates() carries string ids")
check(sx.get("V27N04-02") == ("green tea from the hills", {"kind": "drink"}) and sx.get("海の話")[1] == {}, "get(id): the text and its fields")
refused(lambda: sx.get("nobody"), "get of an id nobody has", exc=KeyError)
sx.set_fields("海の話", {"kind": "travel"})
check([x.id for x in sx.search("ship sea apples", k=4, where={"kind": "travel"})] == ["海の話"], "set_fields by a string id")
refused(lambda: sx.set_fields("nobody", {"a": 1}), "set_fields of an id nobody has", "nobody", exc=KeyError)
refused(lambda: sx.add(["x"], ids=["pie"]), "a string id that is already there is refused", "'pie'")
refused(lambda: sx.add(["x"]), "add without ids to an index of string ids", "strings")
refused(lambda: sx.add(["x"], ids=[7]), "a number as id in an index of string ids", "strings")
refused(lambda: sx.add(["x", "y"], ids=["a", 3]), "strings and numbers mixed", "all strings")
refused(lambda: sx.add(["x", "y"], ids=["a", "a"]), "the same string id twice", "twice")
refused(lambda: sx.add(["x"], ids=[""]), "an empty string as id")
refused(lambda: sx.search("apples", filter=[1]), "filter= with numbers in an index of string ids", "strings")
refused(lambda: sx.search("apples", filter="pie"), "filter= as one string", "list")
refused(lambda: sx.delete(3), "delete with a number in an index of string ids", "strings")
check(len(sx) == 4 and sorted(x.id for x in sx.search("apples", k=2)) == ["doc/apple.txt", "pie"], "the refused calls left the index as it was")
sx.add(["a pie of cherries, no apples"], ids=["pie"], replace=True)
check(len(sx) == 4 and "cherries" in sx.get("pie")[0] and sx.get("pie")[1] == {}, "replace=True by a string id: the new text, the old fields gone")
check(sx.delete("V27N04-02") is True and sx.delete("V27N04-02") is False and sx.delete("nobody") is False and len(sx) == 3 and "V27N04-02" not in sx.ids(), "delete by a string id")
sx.add(["green tea again"], ids=["V27N04-02"])
check(sx.get("V27N04-02")[0] == "green tea again" and [x.id for x in sx.search("green tea", k=1)] == ["V27N04-02"], "a deleted string id can be added again")
for keyx in (None, "合言葉"):
    dx = tempfile.mkdtemp()
    try:
        sx.save(dx, key=keyx)
        raw = b"".join(open(os.path.join(dx, n), "rb").read() for n in os.listdir(dx))
        check((b"doc/apple.txt" in raw) == (keyx is None), "saved " + ("plain: the ids are in names.json" if keyx is None else "with a key: the ids cannot be read in the folder"))
        import json as _json
        check(_json.load(open(os.path.join(dx, "meta.json")))["format"] == 4, "an index of string ids is format 4 (an older version refuses it)")
        lx = TextIndex.load(dx, key=keyx, dense=dense, sparse=sparse, verbose=False)
        check(sorted(lx.ids()) == sorted(sx.ids()) and [x.id for x in lx.search("apples", k=1)] == [sx.search("apples", k=1)[0].id]
              and lx.get("海の話") == sx.get("海の話") and lx.delete("pie") and lx.add(["new"], ids=["n1"]) == ["n1"] and len(lx) == 4,
              "loaded" + (" with the key" if keyx else "") + ": the same ids, answers and fields; delete and add go on")
    finally:
        shutil.rmtree(dx, ignore_errors=True)
nx = new(); nx.add(["red apples", "green tea"])
refused(lambda: nx.add(["x"], ids=["s"]), "a string id in an index that numbers its texts", "whole numbers")
refused(lambda: nx.delete("0"), "delete(\"0\") in an index that numbers its texts (was taken as 0)")
check(nx.ids() == [0, 1] and nx.get(1)[0] == "green tea" and nx.search("tea", k=1)[0].id == 1, "an index of numbers: ids() and get() too; answers as before")
dn = tempfile.mkdtemp()
try:
    nx.save(dn)
    check(_json.load(open(os.path.join(dn, "meta.json")))["format"] == 3 and not os.path.exists(os.path.join(dn, "names.json")), "an index of numbers is still saved as format 3")
finally:
    shutil.rmtree(dn, ignore_errors=True)
ex = new(); check(ex.delete("nobody") is False and ex.ids() == [], "an empty index: delete of a string id is False")
tx_ = new(); tx_.add(["red apples in the market", "green tea from the hills", "a ship crossing the sea"] * 20, ids=[f"t{i}" for i in range(60)])
w_, table_ = tx_.tune(["apples market", "tea hills", "ship sea"] * 20, [{"t0"}, ["t1"], {"t2": 1.0}] * 20, k=5)
check(0.0 <= w_ <= 1.0 and max(v for _, v in table_) > 0.0, "tune() takes the right answers as string ids")

state = {"fail_at": None, "calls": 0}
def flaky(texts, is_query):
    if not is_query:
        state["calls"] += 1
        if state["fail_at"] is not None and state["calls"] >= state["fail_at"]: raise ConnectionError("the model is away")
    return dense(texts, is_query)
fx = TextIndex(dense=flaky, sparse=sparse, sparse_dim=VOC, lang="toy", verbose=False)
fx.add(["red apples", "green tea"], ids=["keep1", "keep2"])
state["calls"] = 0; state["fail_at"] = 2
try:
    fx.add([f"text number {i} about ships" for i in range(6)], ids=[f"A{i}" for i in range(6)], batch=2); failed = False
except ConnectionError:
    failed = True
state["fail_at"] = None
fx.add([f"other text {i} about tea" for i in range(6)], ids=[f"B{i}" for i in range(6)], batch=2)
names_ok = len(set(fx._num.values())) == len(fx._num) and all(fx._name[n] == s_ for s_, n in fx._num.items()) and set(fx._name) == fx._ids
got_ids = [x.id for x in fx.search("apples tea ships other text number", k=20)]
check(failed and names_ok and len(got_ids) == len(set(got_ids)) == len(fx) and fx.get("keep1")[0] == "red apples" and fx.get("B0")[0] == "other text 0 about tea"
      and all(fx.get(i)[0].startswith("text number") for i in fx.ids() if i.startswith("A")),
      f"an add() that failed half way: the next add() gets numbers of its own, every id answers with its own text ({len(fx)} texts)")
fx.add(["A0 again"], ids=["A0"], replace=True); check(fx.get("A0")[0] == "A0 again" and len(set(fx._num.values())) == len(fx._num), "and a text of the failed call can be replaced")
state["calls"] = 0; state["fail_at"] = 2
try:
    fx.add(["keep1 rewritten", "keep2 rewritten", "B0 rewritten", "brand new"], ids=["keep1", "keep2", "B0", "N1"], replace=True, batch=2); failed = False
except ConnectionError:
    failed = True
state["fail_at"] = None
check(failed and fx.get("keep1")[0] == "red apples" and fx.get("keep2")[0] == "green tea" and fx.get("B0")[0] == "other text 0 about tea" and "N1" not in fx.ids()
      and fx.search("red apples", k=1)[0].id == "keep1", "replace=True with a model that fails: the old texts are all still there and still found")
fx.add(["keep1 rewritten", "brand new"], ids=["keep1", "N1"], replace=True)
check(fx.get("keep1")[0] == "keep1 rewritten" and fx.get("N1")[0] == "brand new" and [x.id for x in fx.search("red apples", k=30)].count("keep1") <= 1
      and len(set(fx._num.values())) == len(fx._num), "and the same replace goes through afterwards")
nn = new(); nn.add(["zero", "one", "two", "three"])
refused(lambda: nn.delete(3.7), "delete(3.7) in an index of numbers (removed text 3)")
refused(lambda: nn.delete(True), "delete(True) (removed text 1)")
check(len(nn) == 4 and nn.delete(np.int64(3)) is True and len(nn) == 3, "delete takes a numpy whole number")
bigr = new(); bigr.add(["a", "b", "c"], fields=[{"n": 2 ** 53}, {"n": 5}, {"n": 2 ** 53 - 1}])
check(sorted(int(x) for x in bigr._where(None, {"n": {"$lt": 2 ** 53 + 1}})) == [0, 1, 2] and sorted(int(x) for x in bigr._where(None, {"n": {"$lt": 10 ** 400}})) == [0, 1, 2]
      and sorted(int(x) for x in bigr._where(None, {"n": {"$gt": -10 ** 400}})) == [0, 1, 2], "a range bound a float cannot hold (2**53 + 1, 10**400) is compared exactly")
dk = tempfile.mkdtemp()
try:
    refused(lambda: nn.save(dk, key=""), "save with an empty key is refused", "empty")
    check(os.listdir(dk) == [], "and nothing was written")
    sx.save(dk); lk = TextIndex.load(dk, key="a key for another index", dense=dense, sparse=sparse, verbose=False)
    check(sorted(lk.ids()) == sorted(sx.ids()) and lk.get("pie") == sx.get("pie"), "an index saved without a key opens when a key is given (its ids and fields are read)")
finally:
    shutil.rmtree(dk, ignore_errors=True)

vr = np.random.default_rng(11); VX = vr.standard_normal((300, 24)).astype(np.float32)
vnames = [f"doc-{i:03d}" for i in range(300)]
vi = TextIndex(mode="dense", dense="vectors", verbose=False)
got = vi.add([f"text of {n}" for n in vnames], ids=vnames, vectors=VX, fields=[{"even": i % 2 == 0, "n": i} for i in range(300)])
check(got == vnames and len(vi) == 300, "add(texts, ids=strings, vectors=): 300 in")
h = vi.search(vector=VX[17], k=3)
check(h[0].id == "doc-017" and h[0].text == "text of doc-017" and h[0].fields == {"even": False, "n": 17} and abs(h[0].score - 1.0) < 0.02, f"search(vector=) finds the vector itself, with its id, text and fields ({h[0].id}, {h[0].score:.3f})")
qv = VX[17] + 0.3 * vr.standard_normal(24).astype(np.float32)
cos = (VX @ qv) / (np.linalg.norm(VX, axis=1) * np.linalg.norm(qv)); best = [vnames[j] for j in np.argsort(-cos)[:10]]
check([x.id for x in vi.search("ignored", vector=qv, k=10)] == best, "the 10 nearest by cosine, in order (the question's words play no part in mode='dense')")
ev = [j for j in np.argsort(-cos) if j % 2 == 0 and j >= 100][:5]
check([x.id for x in vi.search(vector=qv, k=5, where={"even": True, "n": {"$gte": 100}})] == [vnames[j] for j in ev], "where= on the fields")
check([x.id for x in vi.search(vector=qv, k=2, filter=["doc-005", "doc-250"])] == sorted(["doc-005", "doc-250"], key=lambda n: -cos[int(n[4:])]), "filter= by string ids")
refused(lambda: vi.search("a question"), "search without vector= is refused", "vector=")
refused(lambda: vi.search(vector=VX[0][:10]), "a vector of another length is refused", "numbers")
refused(lambda: vi.search(vector=np.full(24, np.nan, dtype=np.float32)), "a vector with NaN is refused", "NaN")
refused(lambda: vi.add(["x"], ids=["new"]), "add without vectors= is refused", "vectors=")
refused(lambda: vi.add(["x", "y"], ids=["n1", "n2"], vectors=VX[:1]), "one vector per text", "one vector")
refused(lambda: vi.add(["x"], ids=["n1"], vectors=VX[:1, :5]), "vectors of another length are refused", "numbers")
refused(lambda: new().add(["x"], vectors=VX[:1]), "vectors= to an index with a model is refused", "dense='vectors'")
refused(lambda: new().search("x", vector=VX[0]), "vector= to an index with a model is refused", "dense='vectors'")
refused(lambda: TextIndex(mode="dense", dense="vector"), "dense= as another word is refused", "vectors")
check(len(vi) == 300 and "n1" not in vi.ids(), "the refused calls left the index as it was")
vi.add(["the new text of 17"], ids=["doc-017"], vectors=VX[40:41], replace=True)
h = vi.search(vector=VX[40], k=2)
check(sorted(x.id for x in h) == ["doc-017", "doc-040"] and vi.get("doc-017")[0] == "the new text of 17" and len(vi) == 300, "replace=True puts a new vector under the id")
check(vi.delete("doc-040") is True and [x.id for x in vi.search(vector=VX[40], k=1)] == ["doc-017"], "delete")
vi.add("one text", ids=["single"], vectors=VX[41] * 2.0); check(vi.search(vector=VX[41], k=1)[0].id in ("single", "doc-041"), "one text with one vector (not a table)")
dv = tempfile.mkdtemp()
try:
    vi.save(dv, key="k1"); raw = b"".join(open(os.path.join(dv, n), "rb").read() for n in os.listdir(dv) if n != "meta.json")
    vl = TextIndex.load(dv, key="k1", verbose=False)
    check(b"doc-017" not in raw and b"the new text" not in raw and [x.id for x in vl.search(vector=qv, k=10, where={"even": True})] == [x.id for x in vi.search(vector=qv, k=10, where={"even": True})]
          and vl.get("doc-017") == vi.get("doc-017"), "saved with a key and opened again: no dense= needed, the same answers; ids and texts are not readable in the folder")
    vl.add(["later"], ids=["later"], vectors=VX[40:41]); check(vl.search(vector=VX[40], k=1)[0].id in ("later", "doc-017") and len(vl) == len(vi) + 1, "and takes more vectors")
    refused(lambda: vl.search("x"), "the opened index still asks for vector=", "vector=")
finally:
    shutil.rmtree(dv, ignore_errors=True)
# vectors, ids and fields only (no texts)
vo = TextIndex(mode="dense", dense="vectors", verbose=False); vo.add(vectors=VX[:50], fields=[{"n": i} for i in range(50)])
h = vo.search(vector=VX[7], k=1)
check(h[0].id == 7 and h[0].fields == {"n": 7} and h[0].text == "", "add(vectors=) without texts: numbered 0, 1, 2 ..., fields kept")
# your vectors for the meaning, the words by character pairs (nothing to download)
hy = TextIndex("en", dense="vectors", sparse="bm25", verbose=False)
hwords = ["the harbour has three piers", "walnut trees stand by the mill", "copper kettles are sold on fridays", "a long text about lanterns. " * 80]
hy.add(hwords, ids=["h", "w", "c", "l"], vectors=VX[:4])
a = hy.search("walnut trees", vector=VX[0], k=4)
check({a[0].id, a[1].id} == {"h", "w"} and a[0].dense_rank is not None and len(hy) == 4, f"hybrid: your vectors and the words together ({[x.id for x in a]})")
check(hy.search("lanterns", vector=VX[3], k=1)[0].id == "l" and hy._nside["d"] == 4 and hy._nside["s"] > 4, "a long text: one vector for the whole, the word side in parts")
refused(lambda: hy.search("walnut trees"), "hybrid: search without vector= is refused", "vector=")
c = hy.candidates("walnut trees", vector=VX[0]); check(any(x.id == "w" and x.sparse_rank == 1 for x in c) and any(x.id == "h" and x.dense_rank == 1 for x in c), "candidates(vector=)")
refused(lambda: hy.tune(["q"], [["h"]]), "tune is refused for your own vectors", "own vectors", exc=RuntimeError)
import threading as _th
errs = []
def _ask(j):
    for _ in range(30):
        if vi.search(vector=VX[100 + j], k=1)[0].id != vnames[100 + j]: errs.append(j)
ths = [_th.Thread(target=_ask, args=(j,)) for j in range(6)]; [t.start() for t in ths]; [t.join() for t in ths]
check(not errs, "six threads asking at once: each gets the answer to its own vector")

# folders whose names are not plain letters: the files land inside the folder and are read back
pb = tempfile.mkdtemp()
try:
    names = ["索引", "索引2", "表の索引", "ソ連", "한글", "with space"]
    for nm in names:
        d = os.path.join(pb, nm); os.makedirs(d)
        try:
            px = new(); px.add(["red apples", "green tea"], ids=["a", "b"]); px.save(os.path.join(d, "t"), key="k")
            py = TextIndex.load(os.path.join(d, "t"), key="k", dense=dense, sparse=sparse, verbose=False)
            kv = KciVec(8); kv.add_many(np.arange(20), np.random.default_rng(3).standard_normal((20, 8)).astype(np.float32)); kv.build(); kv.save(os.path.join(d, "v.kv"))
            kw = KciVec.load(os.path.join(d, "v.kv"))
            okp = (py.search("green tea", k=1)[0].id == "b" and {"sparse.kcs", "dense.kvec"} <= set(os.listdir(os.path.join(d, "t"))) and sorted(os.listdir(d)) == ["t", "v.kv"] and len(kw.search(np.ones(8, dtype=np.float32), 3)) == 3)
        except Exception as e:
            okp = False; nm = f"{nm}: {type(e).__name__} {e}"
        check(okp, f"a folder named {ascii(nm)}: saved inside it and read back")
    check(sorted(os.listdir(pb)) == sorted(names), "and nothing was written beside the folders")
finally:
    shutil.rmtree(pb, ignore_errors=True)

# save / load, plain and with a key
tmp = tempfile.mkdtemp()
try:
    a = [(x.id, x.fields) for x in ix.search("server backup", k=5, where={"dept": "it", "year": {"$lt": 2010}})]
    p = os.path.join(tmp, "plain"); ix.save(p)
    w = TextIndex.load(p, dense=dense, sparse=sparse, verbose=False)
    check(os.path.exists(os.path.join(p, "fields.json")) and [(x.id, x.fields) for x in w.search("server backup", k=5, where={"dept": "it", "year": {"$lt": 2010}})] == a and len(a) == 5,
          "save / load keeps the fields")
    q = os.path.join(tmp, "locked"); ix.save(q, key="pass")
    raw = open(os.path.join(q, "fields.kct"), "rb").read()
    check(not os.path.exists(os.path.join(q, "fields.json")) and b"dept" not in raw and b"finance" not in raw, "with a key the fields are not readable in the folder")
    w = TextIndex.load(q, key="pass", dense=dense, sparse=sparse, verbose=False)
    check([(x.id, x.fields) for x in w.search("server backup", k=5, where={"dept": "it", "year": {"$lt": 2010}})] == a, "and come back with the key")
    refused(lambda: TextIndex.load(q, key="wrong", dense=dense, sparse=sparse, verbose=False), "a wrong key is refused", exc=RuntimeError)
    ix.save(q)
    check(not os.path.exists(os.path.join(q, "fields.kct")) and os.path.exists(os.path.join(q, "fields.json")), "saving plain over a locked save removes the locked fields")
    os.remove(os.path.join(q, "fields.json"))
    refused(lambda: TextIndex.load(q, dense=dense, sparse=sparse, verbose=False), "a save whose fields file is gone is refused", "fields", exc=RuntimeError)
    plain = new(); plain.add(texts[:20]); plain.save(p)
    check(not os.path.exists(os.path.join(p, "fields.json")), "an index without fields writes no fields file (and removes an old one)")
    w = TextIndex.load(p, dense=dense, sparse=sparse, verbose=False)
    refused(lambda: w.search("paid leave", where={"dept": "it"}), "where on an index without fields says so", "no record has any field")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

mr = np.random.default_rng(23); MX = (mr.standard_normal((400, 16)) * mr.uniform(0.3, 3.0, size=(400, 1))).astype(np.float32)
mn = [f"m-{i:03d}" for i in range(400)]; mq = [(MX[j] + 0.4 * mr.standard_normal(16)).astype(np.float32) for j in (3, 77, 150, 311, 399)]
def truth(q, metric, k, keep=None):
    if metric == "l2": sc = ((MX - q) ** 2).sum(axis=1)
    elif metric == "ip": sc = -(MX @ q)
    else: sc = -(MX @ q) / (np.linalg.norm(MX, axis=1) * np.linalg.norm(q))
    order = [j for j in np.argsort(sc, kind="stable") if keep is None or keep(j)][:k]
    return [mn[j] for j in order], [float(sc[j]) if metric == "l2" else -float(sc[j]) for j in order]
orders = {}
for metric in ("cosine", "l2", "ip"):
    mi = TextIndex(mode="dense", dense="vectors", metric=metric, verbose=False)
    mi.add([f"text {n}" for n in mn], ids=mn, vectors=MX, fields=[{"n": i, "even": i % 2 == 0} for i in range(400)])
    bad = 0
    for q in mq:
        got = mi.search(vector=q, k=10); want, sc = truth(q, metric, 10)
        if [h.id for h in got] != want or not np.allclose([h.score for h in got], sc, rtol=2e-3, atol=2e-3): bad += 1
        got = mi.search(vector=q, k=5, where={"even": True, "n": {"$gte": 100}})
        if [h.id for h in got] != truth(q, metric, 5, keep=lambda j: j % 2 == 0 and j >= 100)[0]: bad += 1
    check(bad == 0, f"metric={metric!r}: the 10 nearest and their scores as worked out from the vectors, with and without where= ({bad} of 10 differ)")
    orders[metric] = [h.id for h in mi.search(vector=mq[0], k=10)]
    mi.add(["a new text"], ids=["m-003"], vectors=MX[200:201] * 0.9, replace=True); mi.delete("m-077")
    keep, MX = MX, MX.copy(); MX[3] = keep[200] * 0.9         # the truth for the changed index
    got = [h.id for h in mi.search(vector=mq[0], k=10)]; want = truth(mq[0], metric, 10, keep=lambda j: j != 77)[0]; MX = keep
    check(got == want and "m-077" not in mi.ids() and len(mi) == 399 and mi.metric == metric, f"metric={metric!r}: after a replace and a delete, still the 10 nearest")
    dm = tempfile.mkdtemp(prefix="kv_metric_")
    try:
        mi.save(os.path.join(dm, "i"), key="k"); mb = TextIndex.load(os.path.join(dm, "i"), key="k", verbose=False)
        a1 = [(h.id, round(h.score, 3)) for h in mi.search(vector=mq[1], k=8)]; b1 = [(h.id, round(h.score, 3)) for h in mb.search(vector=mq[1], k=8)]
        check(a1 == b1 and mb.metric == metric, f"metric={metric!r}: saved and opened again, the same answers; the metric is read from the file")
    finally:
        shutil.rmtree(dm, ignore_errors=True)
check(orders["cosine"] != orders["l2"] and orders["cosine"] != orders["ip"] and orders["l2"] != orders["ip"], "the three metrics order these vectors differently (the test can tell them apart)")
hm = TextIndex("en", mode="hybrid", dense="vectors", sparse="bm25", metric="l2", verbose=False)
hm.add([f"text {n} " + ("zebra" if i == 250 else "") for i, n in enumerate(mn)], ids=mn, vectors=MX)
got = [h.id for h in hm.search("zebra", vector=mq[0], k=3)]
check(set(got[:2]) == {"m-250", truth(mq[0], "l2", 1)[0][0]}, f"metric='l2' in a hybrid index: the nearest by distance and the text with the word lead ({got})")
refused(lambda: TextIndex(mode="dense", dense="vectors", metric="dot"), "another word for metric= is refused", "metric")
refused(lambda: TextIndex("ja", mode="sparse", sparse="bm25", metric="l2"), "metric= without vectors of your own is refused", "dense='vectors'")
refused(lambda: TextIndex(mode="dense", dense=lambda t, q: np.zeros((len(t), 4), dtype=np.float32), metric="ip"), "metric= with a dense= function is refused", "dense='vectors'")

print("test_where.py:", "all OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
