-- kci_vec_pg 0.4 -> 0.5: kci_vec_index.dim, the vector length of the table (see kci_vec_pg--0.5.sql).
-- The length of existing indexes is read here from one row of each table. Order: install the new files (make
-- install), restart the server (the preloaded library), then ALTER EXTENSION kci_vec_pg UPDATE; Between the
-- restart and the update everything works as in 0.4 (the library sees no dim column and checks nothing).
\echo Use "ALTER EXTENSION kci_vec_pg UPDATE" to load this file. \quit

ALTER TABLE kci_vec_index ADD COLUMN IF NOT EXISTS dim int;

DO $$
DECLARE r record; d int;
BEGIN
  FOR r IN SELECT name, rel, vec_col FROM kci_vec_index WHERE dim IS NULL LOOP
    BEGIN
      EXECUTE format('SELECT array_length((%I)::real[], 1) FROM %s WHERE %I IS NOT NULL LIMIT 1', r.vec_col, r.rel, r.vec_col) INTO d;
      UPDATE kci_vec_index SET dim = d WHERE name = r.name;
    EXCEPTION WHEN others THEN NULL;   -- a table that cannot be read now: dim stays NULL (the next build sets it)
    END;
  END LOOP;
END $$;
