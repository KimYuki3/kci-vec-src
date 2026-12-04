-- kci_vec_pg 0.3 -> 0.4: kci_vec_search without nprobe gives the exact answer (nprobe 0), no row missed. To
-- keep the old speed on large tables, pass nprobe (and rerank) yourself: kci_vec_search(name, q, k, 32, 100).
-- The library is not changed: no restart is needed, only ALTER EXTENSION kci_vec_pg UPDATE;
\echo Use "ALTER EXTENSION kci_vec_pg UPDATE" to load this file. \quit

CREATE OR REPLACE FUNCTION kci_vec_search(name text, q real[], k int DEFAULT 10, nprobe int DEFAULT 0, rerank int DEFAULT 100)
RETURNS TABLE(id bigint, score real)
AS 'MODULE_PATHNAME', 'kci_vec_pg_search' LANGUAGE C STRICT STABLE PARALLEL RESTRICTED ROWS 10;

-- the pgvector form, where 0.3 made it (pgvector was there at CREATE EXTENSION)
DO $do$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_depend d JOIN pg_proc p ON p.oid = d.objid JOIN pg_extension x ON x.oid = d.refobjid
             JOIN pg_type t ON t.oid = p.proargtypes[1]
             WHERE x.extname = 'kci_vec_pg' AND d.deptype = 'e' AND p.proname = 'kci_vec_search' AND p.pronargs = 5
               AND t.typname = 'vector') THEN
    EXECUTE $f$
      CREATE OR REPLACE FUNCTION kci_vec_search(name text, q vector, k int DEFAULT 10, nprobe int DEFAULT 0, rerank int DEFAULT 100)
      RETURNS TABLE(id bigint, score real) LANGUAGE sql STABLE PARALLEL RESTRICTED ROWS 10
      AS 'SELECT * FROM kci_vec_search($1, $2::real[], $3, $4, $5)'
    $f$;
  END IF;
END
$do$;
