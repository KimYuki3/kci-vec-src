"""pg/test_pg_fuzz.py — random check of a tracked table against SQL. Writes a psql script: a tracked table (ids
unique), random INSERT / DELETE / UPDATE of vectors / UPDATE that moves ids (shift to a free id, swap two in
one statement) / refresh, and after each step kci_vec_search(q, k) against the exact answer in SQL for a few
questions. About 4 in 10 questions pass allowed (some live ids, an id never there, maybe one gone). Mismatches
go into fz_bad. python3 pg/test_pg_fuzz.py <seed> <steps> <l2|cosine|ip> > /tmp/fz.sql && psql -d pg0 -Atq -f
/tmp/fz.sql The last lines say "<metric> seed <n>: <wrong> wrong of <checks> checks" (want 0) and show up to 5
of them."""
import random, sys
seed, steps, metric = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
r = random.Random(seed); D = 6
def vec(): return "ARRAY[%s]::real[]" % ",".join("%.4f" % r.uniform(-1, 1) for _ in range(D))
dist = {"l2": "(SELECT sum((a-b)^2) FROM unnest(v, $1) t(a,b))",
        "ip": "-(SELECT sum(a*b) FROM unnest(v, $1) t(a,b))",
        "cosine": "-((SELECT sum(a*b) FROM unnest(v, $1) t(a,b)) / sqrt((SELECT sum(a*a) FROM unnest(v) a)) / sqrt((SELECT sum(b*b) FROM unnest($1) b)))"}[metric]
out = ["\\set ON_ERROR_STOP on", "\\pset pager off", "SET client_min_messages = warning;",
       "DROP EXTENSION IF EXISTS kci_vec_pg CASCADE; CREATE EXTENSION kci_vec_pg;",
       "DROP TABLE IF EXISTS fz; CREATE TABLE fz(id bigint, v real[]);",
       "DROP TABLE IF EXISTS fz_bad; CREATE TABLE fz_bad(step int, k int, got bigint[], want bigint[]);",
       "CREATE OR REPLACE FUNCTION fz_want(real[], int) RETURNS bigint[] LANGUAGE sql AS $$ SELECT array_agg(id ORDER BY id) FROM (SELECT id FROM fz ORDER BY %s, id LIMIT $2) x $$;" % dist,
       "CREATE OR REPLACE FUNCTION fz_got(real[], int) RETURNS bigint[] LANGUAGE sql AS $$ SELECT array_agg(id ORDER BY id) FROM kci_vec_search('fz', $1, $2) $$;",
       "CREATE OR REPLACE FUNCTION fz_want_a(real[], int, bigint[]) RETURNS bigint[] LANGUAGE sql AS $$ SELECT array_agg(id ORDER BY id) FROM (SELECT id FROM fz WHERE id = ANY($3) ORDER BY %s, id LIMIT $2) x $$;" % dist,
       "CREATE OR REPLACE FUNCTION fz_got_a(real[], int, bigint[]) RETURNS bigint[] LANGUAGE sql AS $$ SELECT array_agg(id ORDER BY id) FROM kci_vec_search('fz', $1, $2, 0, 100, $3) $$;"]
live = set(); nxt = 1
for _ in range(300):
    out.append("INSERT INTO fz VALUES (%d, %s);" % (nxt, vec())); live.add(nxt); nxt += 1
out.append("SELECT kci_vec_build('fz', 'fz', 'id', 'v', 0, 0, 0, 0, '%s');" % metric)
out.append("SELECT kci_vec_track('fz');")
for s in range(steps):
    for _ in range(r.randint(1, 6)):
        op = r.random()
        if op < 0.25:
            out.append("INSERT INTO fz VALUES (%d, %s);" % (nxt, vec())); live.add(nxt); nxt += 1
        elif op < 0.4 and len(live) > 20:
            i = r.choice(sorted(live)); out.append("DELETE FROM fz WHERE id = %d;" % i); live.discard(i)
        elif op < 0.6:
            i = r.choice(sorted(live)); out.append("UPDATE fz SET v = %s WHERE id = %d;" % (vec(), i))
        elif op < 0.75:                                     # move an id to a free one
            i = r.choice(sorted(live)); j = nxt; nxt += 1
            out.append("UPDATE fz SET id = %d WHERE id = %d;" % (j, i)); live.discard(i); live.add(j)
        elif op < 0.88 and len(live) > 2:                   # swap two ids in one statement
            a, b = r.sample(sorted(live), 2)
            out.append("UPDATE fz SET id = CASE id WHEN %d THEN %d ELSE %d END WHERE id IN (%d, %d);" % (a, b, a, a, b))
        elif op < 0.94 and len(live) > 3:                   # shift a run of 3 ids up by one into a free slot: 3 rows, ids overlap mid-statement
            top = max(live); run = [top - 2, top - 1, top]
            if all(x in live for x in run):
                out.append("UPDATE fz SET id = id + 1 WHERE id >= %d;" % (top - 2)); live -= set(run); live |= {x + 1 for x in run}; nxt = max(nxt, top + 2)
        else:
            out.append("SELECT kci_vec_refresh('fz');")
    for _ in range(3):
        k = r.choice([1, 5, 20]); q = vec()
        if r.random() < 0.4:
            al = r.sample(sorted(live), min(len(live), r.choice([1, 3, 30]))) + [nxt + 77, 1]
            a = "ARRAY[%s]::bigint[]" % ",".join(map(str, al))
            out.append("INSERT INTO fz_bad SELECT %d, %d, g, w FROM (SELECT fz_got_a(%s, %d, %s) g, fz_want_a(%s, %d, %s) w) x WHERE g IS DISTINCT FROM w;" % (s, k, q, k, a, q, k, a))
            continue
        out.append("INSERT INTO fz_bad SELECT %d, %d, g, w FROM (SELECT fz_got(%s, %d) g, fz_want(%s, %d) w) x WHERE g IS DISTINCT FROM w;" % (s, k, q, k, q, k))
out.append("SELECT '%s seed %d: ' || count(*) || ' wrong of %d checks' FROM fz_bad;" % (metric, seed, steps * 3))
out.append("SELECT step, k, got, want FROM fz_bad ORDER BY step LIMIT 5;")
out.append("SELECT kci_vec_untrack('fz'); SELECT kci_vec_drop('fz'); DROP TABLE fz; DROP TABLE fz_bad;")
print("\n".join(out))
