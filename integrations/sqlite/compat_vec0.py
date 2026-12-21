# The SQL of sqlite-vec's documentation, run on sqlite-vec and on kcivec taking the name vec0: python compat_vec0.py
# Prints every statement whose result differs. Needs the sqlite_vec package for the comparison.
import sqlite3, sys, struct
def f32(*v): return struct.pack("%df" % len(v), *v)
def con(kind):
    c = sqlite3.connect(":memory:"); c.enable_load_extension(True)
    if kind == "kcivec": c.load_extension("./kcivec"); c.execute("select kcivec_as_vec0()")
    else:
        import sqlite_vec; sqlite_vec.load(c)
    return c
S = [
 # --- the README
 ("create virtual table vec_examples using vec0(sample_embedding float[8])", ()),
 ("insert into vec_examples(rowid, sample_embedding) values (1, '[-0.200, 0.250, 0.341, -0.211, 0.645, 0.935, -0.316, -0.924]'), (2, '[0.443, -0.501, 0.355, -0.771, 0.707, -0.708, -0.185, 0.362]'), (3, '[0.716, -0.927, 0.134, 0.052, -0.669, 0.793, -0.634, -0.162]'), (4, '[-0.710, 0.330, 0.656, 0.041, -0.990, 0.726, 0.385, -0.958]')", ()),
 ("select rowid, round(distance, 4) from vec_examples where sample_embedding match '[0.890, 0.544, 0.825, 0.961, 0.358, 0.0196, 0.521, 0.175]' order by distance limit 2", ()),
 # --- vec0 basics
 ("create virtual table vec_items using vec0(embedding float[4])", ()),
 ("insert into vec_items(rowid, embedding) values (?, ?)", (1, f32(0.1, 0.1, 0.1, 0.1))), ("insert into vec_items(rowid, embedding) values (?, ?)", (2, f32(0.2, 0.2, 0.2, 0.2))),
 ("insert into vec_items(rowid, embedding) values (?, ?)", (3, f32(0.3, 0.3, 0.3, 0.3))), ("insert into vec_items(embedding) values (?)", (f32(0.4, 0.4, 0.4, 0.4),)),
 ("select rowid, round(distance, 4) from vec_items where embedding match ? and k = 3", (f32(0.3, 0.3, 0.3, 0.3),)),
 ("select rowid, round(distance, 4) from vec_items where embedding match ? order by distance limit 3", (f32(0.3, 0.3, 0.3, 0.3),)),
 ("select rowid, vec_to_json(embedding) from vec_items where rowid = 2", ()),
 ("select count(*) from vec_items", ()),
 ("update vec_items set embedding = ? where rowid = 1", (f32(0.9, 0.9, 0.9, 0.9),)), ("delete from vec_items where rowid = 2", ()),
 ("select rowid, round(distance, 4) from vec_items where embedding match ? and k = 10", (f32(0.3, 0.3, 0.3, 0.3),)),
 ("select rowid from vec_items order by rowid", ()),
 # --- a key column, metadata columns
 ("create virtual table vec_movies using vec0(movie_id integer primary key, synopsis_embedding float[4], genre text, num_reviews int, mean_rating float, contains_violence boolean)", ()),
 ("insert into vec_movies(movie_id, synopsis_embedding, genre, num_reviews, mean_rating, contains_violence) values (1, '[1,2,3,4]', 'scifi', 153, 3.4, false), (2, '[2,2,3,4]', 'scifi', 524, 4.6, true), (3, '[3,2,3,4]', 'horror', 91, 3.9, true), (4, '[4,2,3,4]', 'scifi', 300, 4.1, false), (5, '[5,2,3,4]', 'comedy', 800, 2.1, false)", ()),
 ("select movie_id, genre, num_reviews, mean_rating, contains_violence, round(distance, 4) from vec_movies where synopsis_embedding match '[1,2,3,4]' and k = 5 and genre = 'scifi' and num_reviews between 100 and 500 and mean_rating > 3.5 and contains_violence = false", ()),
 ("select movie_id from vec_movies where synopsis_embedding match '[1,2,3,4]' and k = 3 and genre in ('horror', 'comedy')", ()),
 ("select movie_id from vec_movies where synopsis_embedding match '[1,2,3,4]' and k = 3 and genre != 'scifi'", ()),
 ("select movie_id, genre from vec_movies where movie_id = 3", ()),
 ("select movie_id from vec_movies where synopsis_embedding match '[1,2,3,4]' and k = 2 and movie_id in (2, 4, 5)", ()),
 # --- partition key
 ("create virtual table vec_documents using vec0(document_id integer primary key, user_id integer partition key, contents_embedding float[4])", ()),
 ("insert into vec_documents(document_id, user_id, contents_embedding) values (1, 123, '[1,1,1,1]'), (2, 123, '[2,2,2,2]'), (3, 456, '[1,1,1,1]'), (4, 123, '[9,9,9,9]')", ()),
 ("select document_id, user_id, round(distance, 4) from vec_documents where contents_embedding match '[1,1,1,1]' and k = 20 and user_id = 123", ()),
 # --- auxiliary columns
 ("create virtual table vec_chunks using vec0(contents_embedding float[4], +contents text)", ()),
 ("insert into vec_chunks(rowid, contents_embedding, contents) values (1, '[1,1,1,1]', 'alpha'), (2, '[2,2,2,2]', 'beta'), (3, '[3.5,3,3,3]', 'gamma')", ()),
 ("select rowid, contents, round(distance, 4) from vec_chunks where contents_embedding match '[2,2,2,2]' and k = 2", ()),
 # --- cosine, table options, a text key
 ("create virtual table vec_cos using vec0(embedding float[3] distance_metric=cosine)", ()),
 ("insert into vec_cos(rowid, embedding) values (1, '[1,0,0]'), (2, '[0,1,0]'), (3, '[1,1,0]')", ()),
 ("select rowid, round(distance, 4) from vec_cos where embedding match '[1,0,0]' and k = 3", ()),
 ("create virtual table vec_opt using vec0(embedding float[3], chunk_size=8)", ()),
 ("insert into vec_opt(rowid, embedding) values (1, '[1,0,0]'), (2, '[0,1,0]')", ()),
 ("select rowid, round(distance, 4) from vec_opt where embedding match '[1,0,0]' and k = 2", ()),
 ("create virtual table vec_txt using vec0(id text primary key, embedding float[3])", ()),
 ("insert into vec_txt(id, embedding) values ('a', '[1,0,0]'), ('b', '[0,1,0]')", ()),
 ("select id, round(distance, 4) from vec_txt where embedding match '[1,0,0]' and k = 2", ()),
 ("create virtual table vec_caps using vec0(embedding FLOAT[3])", ()), ("insert into vec_caps(rowid, embedding) values (1, vec_f32('[1,0,0]'))", ()),
 ("select rowid, round(distance, 4) from vec_caps where embedding match vec_f32('[1,0,0]') and k = 1", ()),
 # --- functions
 ("select vec_length('[1,2,3]'), vec_length(?)", (f32(1, 2),)), ("select round(vec_distance_L2('[1,2]', '[4,6]'), 4), round(vec_distance_cosine('[1,0]', '[0,1]'), 4)", ()),
 ("select vec_to_json(vec_normalize('[3,4]'))", ()), ("select vec_to_json(vec_f32('[0.5, 1, 2]'))", ()), ("select typeof(vec_version())", ()),
 ("select vec_to_json(vec_add('[1,2]', '[3,4]')), vec_to_json(vec_sub('[1,2]', '[3,4]'))", ()), ("select vec_to_json(vec_slice('[1,2,3,4]', 1, 3))", ()),
 ("select round(vec_distance_L1('[1,2]', '[4,6]'), 4)", ()), ("select vec_to_json(vec_quantize_binary('[1,-1,1,-1,1,-1,1,-1]'))", ()),
 ("select rowid, round(vec_distance_L2(embedding, '[1,0,0]'), 4) from vec_cos order by 2 limit 2", ()),
 # --- other vector types, shapes of queries
 ("create virtual table vec_i8 using vec0(embedding int8[4])", ()), ("create virtual table vec_bit using vec0(embedding bit[8])", ()),
 ("create virtual table vec_two using vec0(a float[2], b float[2])", ()),
 ("select rowid from vec_items where embedding match ? and k = 2 and rowid in (1, 3)", (f32(0.3, 0.3, 0.3, 0.3),)),
 ("select rowid, round(distance, 4) from vec_items where embedding match ? and k = 5 and distance < 1.0", (f32(0.3, 0.3, 0.3, 0.3),)),
 ("select * from vec_documents order by 1", ()), ("insert into vec_documents values (9, 456, '[5,5,5,5]')", ()), ("select document_id, user_id from vec_documents where contents_embedding match '[5,5,5,5]' and k = 1", ()),
 ("update vec_documents set user_id = 7 where document_id = 9", ()), ("select document_id, user_id, vec_to_json(contents_embedding) from vec_documents where user_id = 7", ()),
 ("select movie_id, vec_to_json(synopsis_embedding), genre, num_reviews, mean_rating, contains_violence from vec_movies order by movie_id limit 2", ()),
 ("drop table vec_items", ()), ("select count(*) from sqlite_master where name like 'vec_items%'", ()),
]
def run(kind):
    c = con(kind); out = []
    for sql, args in S:
        try: out.append(repr(c.execute(sql, args).fetchall()))
        except Exception as e: out.append("ERROR")
    try: c.commit()
    except Exception as e: print(kind, "COMMIT FAILED:", e)
    return out
a, b = run("sqlite-vec"), run("kcivec"); same = 0
for (sql, _), x, y in zip(S, a, b):
    if x == y: same += 1
    else: print("DIFF  %s\n   sqlite-vec: %s\n   kcivec:     %s" % (sql[:150], x[:160], y[:160]))
print("%d of %d statements give the same result" % (same, len(S)))
