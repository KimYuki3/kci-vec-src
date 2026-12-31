# sqlite-kcivec

SQLite の中でベクトル検索をする拡張です。[KCI-Vec](../../README_ja.md) の上に作ってあり、[sqlite-vec](https://github.com/asg017/sqlite-vec) と同じ形の SQL で使えます。

試験版 (0.1.0a5) です。ファイルの形と SQL は、まだ変わることがあります。

[English](README.md)

```
pip install --pre sqlite-kcivec        # Python
npm install sqlite-kcivec@alpha        # Node.js
```

## sqlite-vec と並べて

同じ SQL を、sqlite-vec と sqlite-kcivec の両方で流した結果です。

**sqlite-vec の GitHub の報告にある場面。** 78 の場面のうち、32 は sqlite-vec 0.1.9 が断るか、違う答えを返しました。sqlite-kcivec では 32 とも通ります。そのうち 29 は 0.1.10-alpha.4 でも変わりません。残りの場面は、1 つ (L1 距離の列、[無いもの](#無いもの)) を除いて差がありませんでした (1 つは動かせませんでした)。

![sqlite-vec でできなかった 32 の場面](img/what_works_ja.png)

**時間と大きさ。** 768 次元を 10 万件 (Nomic の埋め込み)、近い 10 件、L2 距離。

![近い 10 件を探す時間](img/query_time_ja.png)

| | sqlite-vec 0.1.9 | sqlite-vec 0.1.10-alpha.4 | sqlite-kcivec |
|---|---|---|---|
| 正確な検索、1 問 | 112 ms | 72.1 ms | 8.05 ms |
| 近似の索引 (`build-graph-small`) を作ったとき | – | 測っていない | 0.97 ms |
| 10 万件を入れる | 6.5 秒 | 7.2 秒 | 0.78 秒 |
| データベースのファイル | 311 MB | 311 MB | 313 MB (`int8` の列なら 78.5 MB) |
| 探すプロセスのメモリ | 37 MB | 32 MB | 111 MB |

![10 万件を入れる時間](img/insert_time_ja.png)

- Ryzen 7 8845HS、WSL2、SQLite 3.45.1。探す時間は交互に 3 回測った中央値、入れる時間は 1 回です。
- 既定の検索は正確です (答えは全部の行を読んだときと同じ)。近似の索引は、この回の 30 問とも本当の 10 件を返しました。
- メモリは sqlite-vec より多く使います ([メモリ](#メモリ))。表を書き換えたあとの最初の 2 問は表を全部読みます (ここでは 1 問 0.1 秒ほど)。
- sqlite-vec 0.1.10-alpha.4 の近似の索引は、この回は測っていません。

## 試す

```python
import sqlite3, sqlite_kcivec

db = sqlite3.connect("my.db")
db.enable_load_extension(True)
sqlite_kcivec.load(db)

db.execute("create virtual table docs using kcivec(id text primary key, embedding float[4], lang text)")
with db:
    db.execute("insert into docs(id, embedding, lang) values (?, ?, ?)",
               ("a", sqlite_kcivec.serialize_float32([1, 0, 0, 0]), "en"))
    db.execute("insert into docs(id, embedding, lang) values (?, ?, ?)", ("b", "[0.9, 0.1, 0, 0]", "ja"))

q = sqlite_kcivec.serialize_float32([1, 0, 0, 0])
print(db.execute("select id, distance from docs where embedding match ? and k = 2", (q,)).fetchall())
print(db.execute("select id from docs where embedding match ? and lang = 'ja' order by distance limit 1", (q,)).fetchall())
```

Node.js (better-sqlite3、`allowExtension: true` を付けた `node:sqlite`、`bun:sqlite`):

```js
const kcivec = require('sqlite-kcivec');
kcivec.load(db);
db.exec('create virtual table docs using kcivec(embedding float[384])');
```

SQLite の拡張を読み込めるプログラムなら、ライブラリそのもの (`kcivec.so`、`kcivec.dylib`、`kcivec.dll`) を読み込めます: `select load_extension('./kcivec')`。

## sqlite-vec から替えるとき

SQL をそのままにしたいときは、拡張を読み込む 2 行だけ替えます。その接続では `using vec0(...)` が kcivec の表になります。

```python
import sqlite_kcivec                   # 前: import sqlite_vec
sqlite_kcivec.load(db, vec0=True)      # 前: sqlite_vec.load(db)      Node: kcivec.load(db, { vec0: true })     SQL: select kcivec_as_vec0()
```

- sqlite-vec と同じ接続では使えません (断ります)。
- できる表は kcivec の表です。sqlite-vec では開けません。sqlite-vec が作った表を kcivec で開くこともできません (下の 1 文で写します)。
- sqlite-vec の説明書の書き方で書いた 64 文のうち、62 文が両方で同じ結果になります (`compat_vec0.py`)。残りの 2 文は `partition key` の列の UPDATE とそのあとの SELECT です (sqlite-vec は UPDATE を断り、kcivec は実行します)。
- `partition key` と `chunk_size=` は受け取りますが、働きはありません (普通の列になります)。

すでにある `vec0` の表は、両方の拡張を読み込んで (`vec0=True` は付けずに) 1 文で写せます。

```sql
create virtual table docs2 using kcivec(embedding float[768]);
insert into docs2(rowid, embedding) select rowid, embedding from docs;
```

## 書けるもの

**表**

- ベクトルの列を 1 つから 4 つ: `name float[N]`、`name int8[N]`、`name bit[N]` (N は 8 の倍数)。長さは 20,000 次元でも作れます (sqlite-vec の上限は 8,192)。種類・長さ・距離は列ごとに決められ、ほかの列と好きな順に並べられます。
- その前に、必要なら `id integer primary key` か `id text primary key`。
- ほかの列 (`text`、`integer`、`float` など) を 16 個まで。
- 距離: 既定は L2。`float[N] distance_metric=cosine` でコサイン距離。`bit[N]` はハミング距離 (違うビットの数)。

**検索**

- `where embedding match ? and k = 10`、または `where embedding match ? order by distance limit 10`。
- ベクトルの列が複数ある表では、`match` の左に書いた列で探します。
- ほかの列の条件 (`=`、`<`、`in`、`like`、`glob`、`regexp`、`is null`、`is ?`、`is not ?` など) と `rowid in (...)` は、探す前に当てはめます。返るのは、条件に合う行の中で近い k 件です。
- ほかの表との JOIN、`offset`。`k = 10` のあとに `order by ほかの列 limit 5` と書くと、近い 10 件をその列で並べて 5 件返します。
- 既定の検索は正確です (取りこぼしなし)。

**書き込み**

- `insert`、`update`、`delete`、`insert or replace`、`insert or ignore`、トランザクション、SAVEPOINT、ROLLBACK。
- ベクトルは、float32 の blob、文字 `'[0.1, 0.2, ...]'`、または `vec_f32(?)`・`vec_int8(?)`・`vec_bit(?)` で渡します。
- `alter table ... rename to`、`drop table`。
- 行を消すと、その場所はあとの追加が使います。まとまって空いた分はデータベースに返り、`vacuum` でファイルが小さくなります。

**関数**

`vec_f32`、`vec_int8`、`vec_bit`、`vec_length`、`vec_to_json`、`vec_normalize`、`vec_slice`、`vec_type`、`vec_each`、`vec_add`、`vec_sub`、`vec_quantize_int8`、`vec_quantize_binary`、`vec_distance_l2`、`vec_distance_cosine`、`vec_distance_l1`、`vec_distance_hamming`、`vec_version`、`kcivec_version`。

**命令**

命令は、表と同じ名前の列への insert です。

| 命令 | すること |
|---|---|
| `insert into docs(docs) values ('save-index')` | 索引をデータベースの隣のファイルに保存します。開き直して最初の検索で、表を読まずに済みます。このファイルは無くても動きます (データベースだけで足ります)。 |
| `'check-index'` | 保存した索引を表と照らして確かめます。 |
| `'build-graph'` | 近似の検索のための索引を作って保存します。`'ef=128'` で探す幅を変えます。 |
| `'build-graph-small'` | 同じものを、小さいファイルで。 |
| `'drop-index'` | 保存した索引を消します。検索は正確に戻ります。 |
| `'forget=on'`、`'forget=off'` | 消した行を何も残さない ([完全に消す](#完全に消す))。 |
| `select kcivec_key(?)` | この接続が保存する索引のファイルの鍵 ([暗号化](#暗号化))。 |
| `'max-memory=1024'` | この表の索引が使ってよいメモリの上限 (MB)。`0` で上限なし。 |

## 完全に消す

`DELETE` は、表の中のその行のベクトルをゼロで上書きします。それでも行が残りうる場所が 2 つあります。その行があるうちに保存した索引のファイルと、データベースのページです。ページには、ほかの列の古いバイトが残り、その行の古い写し (ベクトルを含む) が残っていることもあります。`'forget=on'` はこの 2 つをふさぎます。

```sql
create virtual table docs using kcivec(id text primary key, embedding float[768], note text);
insert into docs(docs) values ('forget=on');      -- 1 回だけ、行を入れる前に。データベースに残る設定
...
delete from docs where id = 'a';                  -- COMMIT のあと、この行はデータベースのファイルにもその隣にも残らない
```

- この表に書く接続は、どれもそのデータベースの SQLite の `secure_delete` を有効にします。ほかの列とキーも上書きされます。
- 行を消した、またはベクトルを置き換えた COMMIT は、保存した索引を取り除きます。`'save-index'` か `'build-graph'` をもう一度打つまで、検索は正確な検索になります。INSERT では索引はそのままです。
- WAL モードでは、`pragma wal_checkpoint(truncate)` のあとに古いページが無くなります。
- すでに行がある表で有効にしたときは、`VACUUM` を 1 回流します (SQLite が前の行の写しをページに残していることがあるため)。
- 範囲は、このデータベースが書くファイルです。バックアップ、前に取った写し、消したファイルの跡としてディスクに残るものは範囲の外です。

## 暗号化

ベクトルとほかの列はデータベースのファイルの中にあるので、データベースを暗号化するものがそのまま暗号化します。sqlite-kcivec は、ほかの拡張と同じように SQLCipher に読み込めます。データベースのファイルの外にあるのは、保存した索引 (`'save-index'`、`'build-graph'`) です。これはデータベースの隣のファイルです。接続に鍵を渡すと、このファイルも暗号化されます。

```python
db.execute("select kcivec_key(?)", (passphrase,))           # この接続だけ。鍵はメモリの中だけに置く
db.execute("insert into docs(docs) values ('build-graph')")   # 索引のファイルは暗号化して書かれる
```

- ファイルは AES-256-CTR で書き、ファイル全体に AES-256-CMAC のタグを付けます。鍵は、渡されたものから PBKDF2-HMAC-SHA256 で作ります。
- 鍵を持つ接続は、ファイルを自分のメモリに読み込みます (プロセスの間で共有されません。`max-memory` の上限はかかりません)。1 ビットでも書き換えられたファイルは断ります。そのときの検索は表を読み、`'check-index'` が知らせます。
- 鍵のない接続、別の鍵の接続は、表を読んで正確に探します。暗号化した索引の上に、平文の索引を保存することはできません (`'drop-index'` で解けます)。
- SQLCipher (またはほかの暗号化つきの SQLite) を使わないとき、データベースのファイルそのものは平文のままです。`kcivec_key` が守るのは索引のファイルだけです。

## メモリ

既定では、表の索引がメモリに取るのは 256 MB まで (行数 × 長さ × 5 バイト) です。それより大きい表は表そのものから答え、答えは同じです。上限は表ごとに `'max-memory=N'` で、既定は環境変数 `KCIVEC_MEMORY` (MB、0 で上限なし) で変えられます。保存した索引は、上限に関係なく使います。

## 普通の表をそのまま探す

ベクトルをすでに普通の表の列に入れているなら、そのまま探せます。データベースには何も足しません。

```sql
-- docs(id INTEGER PRIMARY KEY, title TEXT, embedding BLOB) があるとして
SELECT d.title, s.distance
FROM kcivec_search('docs', 'embedding', ?, 10) AS s
JOIN docs AS d ON d.rowid = s.rowid
ORDER BY s.distance;

SELECT rowid, distance FROM kcivec_search('docs', 'embedding', ?, 10, 'cosine');   -- 既定は L2
```

- 引数は、表・列・問いのベクトル・件数。続けて、必要なら距離 (`'l2'` か `'cosine'`) と rowid の一覧。
- 列の中身は float32 の blob、int8 の blob、文字 `'[0.1, 0.2, ...]'` のどれか。NULL の行は飛ばします。長さの違うベクトルがあれば誤りにします。
- 答えは正確です。同じ距離の行は、rowid の小さいほうが先です。
- `select kcivec_search_memory(1024)` で、この検索のメモリの上限を接続ごとに変えます (MB。`-1` で上限なし、`0` で索引を持たない)。`select kcivec_search_stats()` で、検索が何をしたかが返ります。

6 つめの引数に rowid の一覧を渡すと、その行の中で近い k 件が返ります。

```sql
SELECT rowid, distance
FROM kcivec_search('docs', 'embedding', ?, 10, 'l2',
                   (SELECT json_group_array(id) FROM docs WHERE lang = 'ja' AND year >= 2020));
```

検索の合間に書き込みがある表は、次の 1 行で、検索のたびに表を全部読み直さずに済みます。

```sql
SELECT kcivec_follow('docs', 'embedding');      -- 小さい表 docs_embedding_kcivec_log とトリガー 3 つを足します
SELECT kcivec_unfollow('docs', 'embedding');    -- それを外します
```

トリガーは普通の SQL なので、`docs` に書く接続はこの拡張を読み込んでいなくてもかまいません。

## Python から: 文書・写真・動画

Python の包みに、5 つのモジュールが入っています (0.1.0a3 から。ソースは [`python/sqlite_kcivec/`](python/sqlite_kcivec))。どれも、手元の SQLite のファイル 1 つにすべてを置きます。モジュールが使う道具は、`pip install --pre "sqlite-kcivec[langchain]"`、`[llamaindex]`、`[photos]`、`[videos]` で一緒に入ります。

| モジュール | 中身 |
|---|---|
| `sqlite_kcivec.langchain` | LangChain のベクトルストア `SQLiteKcivec`。`SQLiteVec` と同じ順番の引数を取ります。 |
| `sqlite_kcivec.llamaindex` | LlamaIndex のベクトルストア `SQLiteKcivecVectorStore`。 |
| `sqlite_kcivec.photos` | `PhotoIndex`: フォルダの写真を、言葉か別の写真で探します。 |
| `sqlite_kcivec.videos` | `VideoIndex`: 言葉か写真で場面を探します。手元にある動画と同じものかどうかも答えます。 |

2 つのストアは、メタデータの条件で絞ってから探します。答えは、条件を通った文章の中で近い順の k 件です。`forget=True` で、消した文章はどのファイルにも残りません。`key="..."` で、保存した索引のファイルを暗号化します。

### LangChain

[LangChain の公式ドキュメントの一覧](https://docs.langchain.com/oss/python/integrations/vectorstores)に `SQLiteKcivec` として載っています。

`pip install --pre "sqlite-kcivec[langchain]"`。`embedding` は LangChain の `Embeddings` なら何でも使えます。

```python
from sqlite_kcivec.langchain import SQLiteKcivec

store = SQLiteKcivec.from_texts(["red apples", "green tea"], embedding,          # 文章・メタデータ・ベクトルは my.db に入る
                                metadatas=[{"kind": "fruit"}, {"kind": "drink"}], ids=["a", "b"],
                                table="docs", db_file="my.db")
store.similarity_search("something to drink", k=1)
store.similarity_search("apples", k=3, filter={"kind": "fruit"})
store.delete(["a"])
retriever = store.as_retriever(search_kwargs={"k": 4})
```

`similarity_search_with_score`、`similarity_search_by_vector`、`max_marginal_relevance_search`、`get_by_ids`、非同期のメソッドもあります。LangChain が配っているベクトルストアの標準の試験 (`langchain-tests`、25 項目) を通っています ([`python/test_langchain_standard.py`](python/test_langchain_standard.py))。

### 写真と動画

```python
from sqlite_kcivec.photos import PhotoIndex
px = PhotoIndex("photos.db")
px.add_folder("C:/Users/me/Pictures")          # 2 回目からは、新しい写真と変わった写真だけを読む
for path, score in px.search("浜辺の犬", k=10): print(score, path)

from sqlite_kcivec.videos import VideoIndex
vx = VideoIndex("videos.db")
vx.add_folder("C:/Users/me/Videos")            # 1 秒に 1 コマを見る
for path, seconds, score in vx.search("浜辺を走る犬", k=5): print(path, seconds, score)
for m in vx.same("C:/Downloads/clip.mp4"):     # clip.mp4 の最初の 1 分を見る
    if m["same"]: print(m["video"], m["offset"], m["speed"])
```

写真と動画には `pip install sentence-transformers pillow av` が要ります。モデルは最初に使うときに取り込まれ、あとはネットなしで動きます。日本語でもほかの言語でも探せます。写真や動画そのものは写しません。音は見ていません。

`same()` は、渡した動画が手元のどの動画と同じか、その動画のどこから始まるか、何倍速かを答えます。1 分を見たときの実測です。

| 問い合わせ | 結果 |
|---|---|
| 90 秒の実写 51 本を加工した写し 510 本 (半分の大きさで低画質、字幕とロゴ、切り抜き、傾けてぼかす、上下の黒帯、明るくする、頭を切る、前に別の動画を付ける、左右反転、1.25 倍速) | 509 本を同じと判定 |
| アニメ 17 本を加工した写し 170 本 | 170 本を同じと判定 |
| 1.5 倍速と 0.8 倍の写し (51 本ずつ) | 51 本と 51 本を同じと判定、速さも正解 |
| 長い動画 11 本 (10〜30 分) の途中から切った 1 分。そのままと 4 通りの加工で 255 本 | 253 本を正しい場所 (2 秒以内) で同じと判定 |
| 同じ素材の、登録していない動画と部分 (51 本、15 本、36 本) | 同じと答えた数は 0 |

見る時間は 30 秒以上にしてください。20 秒では、登録していない 51 本のうち 5 本を同じと答えました。判定の時間は、12,000 コマを登録した状態で 1 回およそ 0.2 秒です (動画を読む時間は別)。

試験は `python/test_frameworks.py`、`python/test_photos.py`、`python/test_videos.py` です。Windows 11 (x64)、macOS 15 (Apple silicon)、Linux (x86-64) で通っています。

## 無いもの

- 1 つの表に 5 つ以上のベクトルの列。
- L1 距離の列 (`distance_metric=l1`)。関数の `vec_distance_l1` はあります。
- `indexed by rescore(...)` と `diskann(...)`。
- スマホとブラウザ。

## SQLite を通さずに使う

sqlite-kcivec は [KCI-Vec](../../README_ja.md) の上に作ってあります。KCI-Vec は C の 1 ファイルでできた、依存のないベクトルの索引です。SQLite を通さずに、Python (`pip install kci-vec`)、Node.js (`npm install kci-vec`)、C から直接使えます。詳しくは KCI-Vec の README にあります。

## 動く環境

包みには、Windows (x64)、macOS 11 以降 (Apple silicon と Intel)、glibc 2.28 以降の Linux (x86-64 と ARM64) 向けの拡張が入っています。x86-64 向けは AVX2 のある CPU が要ります。

Python の `sqlite3` が拡張を読み込める (`enable_load_extension` がある) ことが要ります。macOS に最初から入っている Python は読み込めません。Homebrew の Python は読み込めます。

## 作り方と試験

```sh
# Linux (x86-64)。sqlite3ext.h が見つからなければ、その場所を -I で足す
gcc -O2 -march=x86-64-v3 -maes -fPIC -shared -I../.. kcivec_sqlite.c ../../kci_vec.c -lpthread -lm -o kcivec.so
for t in test_kcivec_sqlite.py test_kcivec_sqlite2.py test_kcivec_sqlite3.py test_kcivec_sqlite4.py test_kcivec_sqlite5.py test_kcivec_sqlite6.py test_kcivec_sqlite7.py; do python $t; done

# macOS: SDK の sqlite3ext.h では拡張を作れません。Homebrew の SQLite か sqlite.org のものを使います
cc -O2 -mcpu=apple-m1 -fPIC -dynamiclib -I../.. -I/opt/homebrew/opt/sqlite/include kcivec_sqlite.c ../../kci_vec.c -lpthread -lm -o kcivec.dylib

# Windows (MinGW-w64)
gcc -O2 -march=x86-64-v3 -maes -shared -static -static-libgcc -I../.. kcivec_sqlite.c ../../kci_vec.c -o kcivec.dll
```

試験には NumPy の入った Python が要ります。`compat_vec0.py` には `sqlite-vec` の包みも要ります。

ライセンス: MIT。
