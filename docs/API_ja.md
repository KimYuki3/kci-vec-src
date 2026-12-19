# KCI-Vec の使い方 (API の説明書)

版 0.2.15 (2026-11-23)。English: [API.md](API.md)

KCI-Vec を Python と C から使う方法をまとめます。それぞれの関数が何をするか、どの設定から始めるか、守る決まりを書きます。
初めての方は、先に [最初の 10 分](quickstart_text_ja.md) をどうぞ。

```sh
pip install kci-vec          # Linux x86-64 と arm64、Windows x86-64、macOS。Python 3.10 以上
```

ソースから組み立てる場合は、このリポジトリの `clients/python` で `pip install .` です (gcc か clang が要ります)。
C から使う場合は、`kci_vec.c` の 1 ファイルとヘッダ (`kci_vec.h`、`kci_crypt.h`) をそのまま自分のプログラムに入れます。依存はありません。

使い方は 2 通りあります。

| | 使うもの | 向く場面 |
|---|---|---|
| **文章のまま渡す** | `kci_vec.text.TextIndex` | 文章を入れて、質問の文で探したい。ベクトルやモデルのことは任せたい |
| **自分でベクトルを用意する** | `kci_vec.KciVec` | 埋め込みは自分で作っている。画像など、文章以外も扱う。細かく設定したい |

目次: [1. 文章のまま渡す](#1-文章のまま渡す-textindex) · [2. 自分でベクトルを用意する](#2-自分でベクトルを用意する-kcivec) ·
[3. KciVec の関数一覧](#3-kcivec-の関数一覧) · [4. 単語の検索と合わせる](#4-単語の検索と合わせる) ·
[5. 始めるときの設定](#5-始めるときの設定) · [6. 守る決まり](#6-守る決まり) · [7. C の API](#7-c-の-api) · [8. PostgreSQL](#8-postgresql)

---

## 1. 文章のまま渡す (TextIndex)

文章を渡すと、中で索引を作ります。意味で探す側と、単語で探す側の両方を持ち、結果を合わせて返します。

単語の側だけなら、追加で入れるものはありません。言葉の一致で探す形になります。英語などの単語は書かれたとおりに照合するので、`robot` では `robots` としか書いていない文章は見つかりません (下の「意味でも探す」なら見つかります)。

```python
from kci_vec.text import TextIndex

words = TextIndex("ja", mode="sparse", sparse="bm25")   # 言語モデルなし。pip install kci-vec だけで動く
words.add(["パスワードを忘れたときは、情報システム課の内線1234に連絡してください。", "経費の精算は月末締めです。"])
print(words.search("パスワードを忘れた", k=1)[0].text)
```

意味でも探す (言い方が違っても見つける) には、言語モデルを動かすために、追加で次の 2 つが要ります。

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
```

### コードを書かずに使う (コマンド)

```sh
kci-vec add my_index notes/ report.txt       # ファイルやフォルダごと入れる (新しいファイル・変わったファイルは、あとでもう一度)
kci-vec search my_index "有給は何日もらえる"   # 合うファイルと、当たった部分が出ます
kci-vec info my_index --files
kci-vec delete my_index notes/old.txt
```

- `python -m kci_vec ...` と同じです。索引は 1 つのフォルダで、データはこの機械の外に出ません。
- 既定では言葉の一致で探します (追加で入れるものはありません)。答えごとに「質問の言葉のうち何 % が出ているか」を添え、一番上でもわずかなときはそう言います。索引を作るときに `add --meaning` を付けると、意味でも探します (torch と transformers が要ります)。
- UTF-8 か Shift_JIS のテキストファイル、Word (`.docx`)、PowerPoint (`.pptx`)、Excel (`.xlsx`) を読みます。PDF は `pypdf` が入っていれば読みます (`pip install pypdf`)。読めないファイルは飛ばして名前を出します。同じファイルをもう一度入れると、前の中身と入れ替わります。変わっていないファイルは読み直しません (`--again` で読み直します)。フォルダをもう一度入れると、その間に動かした・名前を変えた・捨てたファイルは索引から外れます (`--keep` で残します)。
- ファイルごとに `path`・`name`・`ext`・`modified` (変えた日、`"2026-12-04"` の形)・`size` が付きます: `--where ext=.md`、`--where "modified>=2026-01-01"` (`=` `!=` `>` `>=` `<` `<=`。並べると全部を満たすものだけ)。条件の全体を JSON で渡すこともできます。上から順に打つ手順は [quickstart_cli_ja.md](quickstart_cli_ja.md) にあります。
- `--ask-key` で合言葉を聞いて索引を暗号化します (環境変数 `KCI_VEC_KEY` でも渡せます)。`--json` で答えを JSON で出します。

### 入れて、探す

```python
from kci_vec.text import TextIndex

ix = TextIndex("ja", sparse="bm25")          # "ja" か "en"。最初の 1 回だけ、言語モデルを取ってきます
ix.add([
    "有給休暇は入社半年後に10日付与されます。申請は3営業日前までに上長へ。",
    "経費の精算は月末締めです。領収書の原本を総務に提出してください。",
    "会議室の予約は社内カレンダーから行います。利用は1回2時間までです。",
])                                           # 番号は 0, 1, 2 … と付きます。ids=[...] で自分の番号も渡せます

for hit in ix.search("有給は何日もらえますか", k=2):
    print(hit.id, round(hit.score, 3), hit.text)
```

`search` は `Hit` の一覧を、良い順に返します。`Hit` の中身は次のとおりです。

| 名前 | 中身 |
|---|---|
| `id` | 文章の番号 |
| `score` | 合わせた点数 (大きいほど良い) |
| `text` | 当たった部分の文章 |
| `dense_rank`、`sparse_rank` | 意味の側・単語の側での順位 (その側で見つからなかったら `None`) |
| `span` | 長い文章を分けたとき、当たった部分の位置 (始まり, 終わり) |

### 文章に付ける情報 (ジャンル・年・持ち主など) で絞り込む

```python
from kci_vec.text import TextIndex

lib = TextIndex("ja", mode="sparse", sparse="bm25")
lib.add(["ロボットが絵を習う話。", "探偵が記憶をなくす話。", "ロボットが宇宙基地を乗っ取る話。"],
        fields=[{"genre": "SF", "year": 2004, "tags": ["ロボット"]},
                {"genre": "推理", "year": 2011},
                {"genre": "SF", "year": 2019, "tags": ["ロボット", "宇宙"]}])

for hit in lib.search("ロボット", k=3, where={"genre": "SF", "year": {"$gte": 2010}}):
    print(hit.id, hit.text, hit.fields)
```

- `fields`: 文章 1 つにつき辞書 1 つ (無ければ `None`)。値は文字列・数・`True` / `False`、またはその一覧。
- `where`: 条件に合う文章だけが答えになります。`{"genre": "SF"}` は「その値である」。比べるときは名前の中に書きます: `$eq` `$ne` `$gt` `$gte` `$lt` `$lte` `$in` `$nin` `$contains` `$exists`。`$and`・`$or`・`$not` で条件を組み合わせます。値が一覧のときは、どれか 1 つが合えば合います。
- どの文章にも無い名前を書くと `ValueError` になります (打ち間違いで「0 件」が黙って返るのを防ぐため)。
- `lib.set_fields(番号, {...})` で、あとから情報を付け替えられます (作り直しは起きません)。`save` で一緒に保存され、`key` を渡せば暗号化されます。
- 自分のベクトルを渡す使い方 (`KciVec`) では、`{番号: 情報}` を自分で持ち、`filter=kci_vec.where.ids(情報の辞書, 条件)` を渡します。

### 似た文章が何件あるか (線より上を全部)

```python
hits = ix.search_within("パソコンのパスワードが通らない", score=0.85)   # この点以上の文章を全部。取りこぼしなし
print(len(hits))                                   # 似た件が過去に何件あったか

hits = ix.search_within("パソコンのパスワードが通らない", score="auto")  # 線を点の並びから決める
line, right, total = ix.choose_line(alike=[("パスワードの再設定", 12), ("ログインできない", 40)],
                                    unlike=[("パスワードの再設定", 7), ("ログインできない", 3)])
hits = ix.search_within("パソコンのパスワードが通らない", score="auto", min_score=line)   # 似た件が無ければ []
```

- `search(k=...)` は何であれ k 件を返します。`search_within` は似ている分だけ返します (0 件でも 2,000 件でも)。
- 「似ている」とする点は、モデルと文章で変わります。知っている組をいくつか探して点を見るか、
  `choose_line` に例を渡して決めてください (例は難しいものだけでなく、ふだんのものを)。似ていない例には、
  似た件がない質問のいちばん上の答えも入れてください (「似た件なし」の点の高さが分かります)。
- `score` は必ず渡します: 数か `"auto"` (点がいちばん大きく落ちる所を線にする)。`"auto"` は必ず何かを返します。
  `min_score=` (自分の線) を渡すと、いちばん近い文章でも届かないとき「似た件はない」(`[]`) と答えます。
- 数えるのは意味が似ている文章です (同じ質問の言い換え、同じ種類の件)。質問の答えを含む文章と、同じ話題で
  答えを含まない文章は分けられません。
- 意味の側で探します (ハイブリッドの索引でも)。`hit.score` は意味の側の点です。
- 2 つの質問の組み合わせ (A かつ B、A または B、A だが B ではない) は、2 つの答えの番号の集合で作れます。

### 足す・消す・保存する

```python
new_id = ix.add(["在宅勤務は週2日までです。前日までに申請してください。"])[0]   # 付いた番号の一覧が返ります
ix.delete(1)                                 # 番号 1 の文章を消す。あれば True

ix.save("my_index", key="合言葉")            # フォルダに保存。key を渡すと、索引も文章も暗号化します
ix2 = TextIndex.load("my_index", key="合言葉")   # 合言葉が違えば RuntimeError
print(len(ix2), ix2.search("在宅勤務は何日まで", k=1)[0].text)
```

- `key` を渡さないと、文章は `texts.json` にそのまま書かれます。
- 中身を書き換えるには、同じ番号で `replace=True` を付けて足します: `ix.add(["新しい文章"], ids=[2], replace=True)`。
- 番号の代わりに文字列を使えます (ファイル名、文書番号など): `ix.add(texts, ids=["V27N04-02", "notes/a.txt"])`。そのときは、その索引の番号はすべて文字列になります (答えの `hit.id`、`delete`、`set_fields`、`filter=`)。1 つの索引で数と文字列を混ぜることはできません。

### `TextIndex(lang="ja", mode="hybrid", ...)` の主な引数

| 引数 | 意味 |
|---|---|
| `lang` | `"ja"` か `"en"`。組み込みのモデルを選びます |
| `mode` | `"hybrid"` (意味と単語の両方、既定)、`"dense"` (意味だけ)、`"sparse"` (単語だけ) |
| `sparse="bm25"` | 単語の側を、言語モデルではなく文字の並びの数え上げにします。軽く、モデルを 1 つ取ってこなくて済みます |
| `dense=`、`sparse=` | 組み込みのモデルの代わりに、自分の関数を渡します (`sparse=` に関数を渡すときは `sparse_dim=` も) |
| `dense="vectors"` | ベクトルを自分で渡します (`add(vectors=)`、`search(vector=)`)。「自分で作ったベクトルを、番号・文章・付帯情報と一緒に入れる」を参照 |
| `w_dense` | 合わせるときの、意味の側の重み (0〜1)。渡さなければ言語ごとの既定値 |
| `chunk`、`overlap` | この文字数より長い文章は、部分に分けて索引に入れます。`overlap` は隣の部分と重ねる文字数。`chunk=0` で分けない |
| `sparse_blocks=True` | 5 万件の文章から、単語の側を塊ごとに探します。データによっては速くなりますが、取りこぼします (6 万件で、300 問のうち 14 問が本当の上位 10 件の文章を落とした)。既定は `False` で、単語の側はどの大きさでも正確です (0.2.28 より前は、5 万件からこちらが既定でした) |
| `dedup=True` | 同じ文章が何度も出るデータ (定型文、空の欄) で、同じものを 1 度だけ持ちます |
| `keep_text=False` | 文章そのものを索引に持たせません (番号だけ返します。文章は自分で保管します) |
| `device` | モデルを動かす場所。渡さなければ CPU |
| `verbose=False` | 進み具合の表示を止めます |

### TextIndex の関数

| 関数 | |
|---|---|
| `add(texts, ids=None, batch=256, fields=None, replace=False)` | 文章を足す。付いた番号の一覧を返す。`fields` は上の説明のとおり。`replace=True` で、すでにある番号は新しい文章に差し替え |
| `set_fields(id, fields)` | 1 件の情報を付け替える |
| `ids()` | 入っている文章の番号の一覧 |
| `get(id)` | 番号から 1 件を取り出す: `(文章, 情報)` |
| `delete(id)` | 1 件消す。あれば `True`。ベクトルと単語の重みは、消した印が付いたまま `save` の中身に残る |
| `forget(ids)` | 1 件か一覧を完全に消す。次の `save` のあと、フォルダには何も残らない。あった件数を返す。番号なしで呼ぶと、前に `delete` した分を片付ける。前に保存したフォルダには残っている |
| `build()` | 探せる形にする。`search` が最初に自分で呼ぶので、待つ時を自分で選びたいときだけ呼ぶ |
| `search(query, k=5, filter=None, where=None, rerank=None, select=None, ...)` | 上の説明のとおり。`filter` は、探してよい番号の集まりか、番号 → 真偽の関数。`where` は付けた情報への条件 |
| `search_within(query, score, filter=None, where=None, limit=None, band=0.1, min_score=None)` | (0.2.37) `score` 以上に似た文章を全部、近い順に。取りこぼしなし。`score="auto"` は点の並びから線を決める。上の節を見てください |
| `choose_line(alike, unlike)` | (0.2.37) 自分の例 (`(質問, 番号)` の組) をいちばんよく分ける `search_within` の `score`。`(line, right, total)` を返す |
| `candidates(query, depth_dense=50, depth_sparse=100, filter=None)` | 両方の側が見つけたものを、合わせずにそのまま返す。自分の並べ直しの道具に渡すため |
| `tune(questions, answers, k=10)` | 正解の分かっている質問を 50 問ほど渡すと、意味の側の重みを自分の文章に合わせる。`(重み, 表)` を返す |
| `save(path, key=None)` / `TextIndex.load(path, key=None, ...)` | 上の説明のとおり |
| `len(ix)` | 入っている文章の数 |

`search` の `rerank=` には、`(質問, [文章の一覧]) → 文章ごとの点数` の関数を渡せます (自分で用意した並べ直しのモデル)。
`select=` には、`(質問, [文章の一覧]) → 役に立つ文章の位置の一覧` の関数を渡せます。どちらも、渡さなければ使いません。

---

### LangChain から使う

```py
from kci_vec.langchain import KciVecStore        # pip install langchain-core が要ります

store = KciVecStore.from_texts(["赤いりんご", "緑のお茶"], embedding,
                               metadatas=[{"kind": "fruit"}, {"kind": "drink"}])
store.similarity_search("飲みもの", k=1)                              # [Document(...)]
store.similarity_search("りんご", k=3, filter={"kind": "fruit"})     # 付けた情報 (metadata) で絞る
retriever = store.as_retriever(search_kwargs={"k": 4})
store.similarity_search_by_vector(vector, k=3)                      # 質問を自分のベクトルで渡す
store.max_marginal_relevance_search("りんご", k=3, fetch_k=20)      # 近い 20 件から、似たものばかりにならない 3 件
store.add_embeddings([("黒いコーヒー", vector)], ids=["c"])          # 作ってあるベクトルを入れる (embedding を呼ばない)
store.save_local("my_store", key="合言葉")                            # 文章・情報・番号を暗号化して保存
store = KciVecStore.load_local("my_store", embedding, key="合言葉")
```

- `embedding` は LangChain の Embeddings なら何でも使えます。データはこのプロセスの外に出ません。
- すでにある番号 (id) で足すと、前の文章と入れ替わります。番号は文字列で、渡さなければ自動で付きます。
- `filter`: dict なら「文章に付ける情報で絞り込む」と同じ条件 (`{"page": {"$gte": 3}}`)。関数なら、その文章の情報を受け取って True / False を返します。
- 情報の値は、文字列・数・True / False・None か、その一覧です。点はコサイン (向きの近さ) で、大きいほど近い。

### LlamaIndex から使う

```py
from llama_index.core import VectorStoreIndex, StorageContext
from kci_vec.llamaindex import KciVecVectorStore     # 要るもの: pip install llama-index-core

store = KciVecVectorStore(key="a passphrase")        # key= が無ければ、そのまま保存
index = VectorStoreIndex.from_documents(documents, storage_context=StorageContext.from_defaults(vector_store=store),
                                        embed_model=embed_model)
index.as_retriever(similarity_top_k=3).retrieve("something to drink")
store.persist("my_store")                            # フォルダ。文章・付けた情報・番号を暗号化
store = KciVecVectorStore.from_persist_path("my_store", key="a passphrase")
index = VectorStoreIndex.from_vector_store(store, embed_model=embed_model)
```

- ベクトルは LlamaIndex が `embed_model` で作り、この保管先が文章・付けた情報と一緒に持ちます。データはこのプロセスの外に出ません。
- 絞り込み (`MetadataFilters`): `==` `!=` `>` `>=` `<` `<=` `in` `nin` `any` `all` `contains` `text_match` `is_empty` と、and / or / not。`text_match_insensitive` は断ります。
- 探し方: 既定のものと `"mmr"` (似たものばかりにならない答え。`mmr_threshold`、`mmr_prefetch_factor` / `mmr_prefetch_k` は `vector_store_kwargs` で渡す。点数は質問との近さのまま) は、どの保管先でも答えます。
- `KciVecVectorStore(words=True)` で作ると、文章の単語も持ちます。`"hybrid"` (ベクトルと単語の両方。`alpha` は 0〜1、1 = ベクトルだけ) と `"text_search"` / `"sparse"` (単語だけ、書かれたとおりに照らす) に答えます。英語が主なら `lang="en"`。`words=True` なしの保管先はこれらを断り、作り方を言います。ほかの探し方は名前を挙げて断ります。(MMR と `words=True` は 0.2.30 から。)
- 付けた情報の値: 文字列、数、True / False、None。`persist` は手元のフォルダに書きます (`fs=` は使いません)。点数は cosine で、大きいほど近い。
- 確かめたのは llama-index-core 0.14.26 (Linux、Windows) です。

### Chroma や faiss 向けに書いたコードから使う

import の 1 行を替えるだけで、ほかはそのまま動きます。どの検索も、本当に近いものを取りこぼさずに返します。

```py
from kci_vec import chroma as chromadb               # 前は: import chromadb
client = chromadb.PersistentClient(path="./db")      # メモリの中だけなら chromadb.Client()
col = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
col.add(ids=["a", "b"], embeddings=vectors[:2], documents=["赤いりんご", "緑茶"], metadatas=[{"kind": "fruit"}, {"kind": "drink"}])
res = col.query(query_embeddings=[question_vector], n_results=1, where={"kind": "drink"})
print(res["ids"][0], res["distances"][0], res["documents"][0])
```

```py
from kci_vec import faiss                            # 前は: import faiss
index = faiss.IndexFlatIP(384)
index.add(vectors)                                   # float32 [件数, 384]
D, I = index.search(queries, 10)                     # どちらも [質問の数, 10]。faiss と同じ形
faiss.write_index(index, "my.index"); index = faiss.read_index("my.index")
```

- Chroma: `Client` / `PersistentClient`、集まりの関数 `add`・`upsert`・`update`・`query`・`get`・`delete`・`count`・`peek`・`modify`。`where` ($eq $ne $gt $gte $lt $lte $in $nin $contains $and $or) と `where_document` ($contains $not_contains $regex $not_regex) が使えます。距離は Chroma と同じ値です (既定の `l2` は距離の 2 乗、`cosine` は 1 − cosine、`ip` は 1 − 内積)。ベクトルなしの文章には、Chroma と同じく `embedding_function=` が要ります。渡さないときは、Chroma の既定と同じモデル (all-MiniLM-L6-v2) を transformers で読みます。`PersistentClient` のフォルダは kci-vec 独自の形で、chromadb のフォルダとは互いに開けません。`HttpClient` (サーバーにつなぐ口) はありません。
- faiss: `IndexFlatL2`・`IndexFlatIP`・`IndexFlat`・`IndexIDMap`。`IndexHNSWFlat` / `IndexIVFFlat` も受け付け、平らな索引と同じく取りこぼしのない答えを返します (調整の設定は受け取って使いません)。`add`・`add_with_ids`・`search`・`remove_ids`・`reconstruct`・`reset`・`normalize_L2`・`write_index` / `read_index` (kci-vec 独自のファイル)。`range_search` と圧縮の索引 (PQ、SQ) はありません。
- どちらも索引とは別にベクトルの写しを持ちます (ベクトルの約 2 倍のメモリ)。足したあとの最初の検索で索引を作ります (10 万件 x 384 次元で約 1.3 秒)。そのあとの追加は、作り直さずに入ります。
- chromadb 1.5.9 と faiss-cpu 1.16.1 と並べて確かめました。faiss の平らな索引と同じ答えで、Chroma より遠いものを返すことはありません。

### 自分で作ったベクトルを、番号・文章・付帯情報と一緒に入れる

ベクトルをよそで作るとき (embedding の API、自分のモデル) は、`dense="vectors"` で、文字列の番号・文章・付帯情報と一緒に入れられます。言語モデルは動かず、何も落としてきません。

```python
import numpy as np
from kci_vec.text import TextIndex

vecs = np.random.default_rng(0).standard_normal((3, 384)).astype(np.float32)    # ここは自分のベクトルに置き換える
ix = TextIndex(mode="dense", dense="vectors")
ix.add(["red apples", "green tea", "black coffee"], ids=["a", "b", "c"], vectors=vecs,
       fields=[{"kind": "fruit"}, {"kind": "drink"}, {"kind": "drink"}])
for hit in ix.search(vector=vecs[1], k=2, where={"kind": "drink"}):
    print(hit.id, round(hit.score, 3), hit.text, hit.fields)
ix.save("my_vectors", key="a passphrase")
ix = TextIndex.load("my_vectors", key="a passphrase")
```

- `add(texts, vectors=...)`: 文章 1 つにベクトル 1 つ。cosine で比べます。`texts` は省けます (`add(vectors=..., ids=...)`)。そのときはベクトルと番号と付帯情報だけの索引になります。
- `search(vector=...)`: 質問のベクトルを渡します。番号、`fields`、`where=`、`filter=`、`replace=True`、`delete`、暗号化した `save` は、文章のときと同じです。
- ベクトルは cosine で比べます。`TextIndex(mode="dense", dense="vectors", metric="l2")` は距離で (点数は距離の 2 乗で、小さいほど近い)、`metric="ip"` は内積で (大きいほど近い) 比べます。長さに意味のあるベクトル向けです。(0.2.30 から。LangChain・LlamaIndex の部品は cosine のままです。)
- 言葉の一致も合わせる: `TextIndex("ja", dense="vectors", sparse="bm25")` で作り、`search("質問の文", vector=v)`。意味は自分のベクトルで、言葉は書いてあるとおりに探します。
- ベクトルの側では文章を切り分けません (1 つのベクトルが文章全体を表します)。
- 細かい設定 (L2 や内積、グラフ、メモリ) が要るときは、下の `KciVec` を使います。そちらの番号は整数だけです。

## 2. 自分でベクトルを用意する (KciVec)

### 2 つの索引

索引は、速く探すための下ごしらえのデータです。2 種類あります。

| | **グラフ方式** (`build()`) | **区分け方式** (`build_lists()`) |
|---|---|---|
| 探し方 | 近いベクトルどうしをつないだ網を、質問に近いほうへたどる | ベクトルをかたまりに分け、質問に近いかたまりだけを調べる |
| 精度を上げるつまみ | `ef` (と `eps`) | `nprobe` と `rerank_n` |
| 速くする選択肢 | 量子化グラフ (`build_qg()`) | `set_probe_gap()` |
| float のベクトルが要るか | 並べ直しと `insert` のときだけ | いつも要る (`rerank > 0`) |
| 追加・削除・保存 | できる | できる |

既定ではコサイン類似度 (向きの近さ) で比べます。ベクトルは足したときに長さ 1 にそろえられます。
ユークリッド距離 (`metric="l2"`) と内積 (`metric="ip"`) も選べます。

どちらが合うかは、データによります。自分のデータで両方を試してください。区分け方式は索引が小さく、設定を合わせやすいです。
量子化グラフは速い代わりに、メモリを多く使います。

### 作って探す

```python
import numpy as np
from kci_vec import KciVec

rng = np.random.default_rng(0)
embeddings = rng.standard_normal((2000, 384)).astype(np.float32)   # ここは自分の埋め込みに置き換える
ids = np.arange(2000)                                              # 自分で決める整数の番号
query = embeddings[7]; queries = embeddings[:5]

v = KciVec(dim=384, rerank=200)        # rerank > 0 で float のベクトルを持っておく (区分け方式には必須)
v.add_many(ids, embeddings)            # embeddings: float32 の [n, dim]
v.build_lists()                        # 区分け方式   (グラフ方式なら v.build())

hits = v.search(query, k=10)           # [(id, score), ...] を良い順に。score はコサイン類似度
found, scores = v.search_many(queries, k=10)   # [nq, k] の配列。k 件に足りない所は -1 / -inf
```

### 属性やアクセス権で絞り込む

```python
hits = v.search(query, k=10, filter={3, 17, 42})          # この番号だけ
hits = v.search(query, k=10, filter=lambda i: i % 2 == 0) # id -> bool の関数でもよい
```

絞り込みは、探した後ではなく、探している最中にかかります。そのため、条件に合うものが少なくても、その中でいちばん近いものが返ります。

- 条件に合うものが全体のわずかなとき: 区分け方式なら `nprobe` と `rerank_n` を、グラフ方式なら `ef` を大きくします。
- ほんの数件しかないとき: 何も指定しなくて構いません。番号の集合・リスト・配列を渡し、それが十分に少なければ、索引の大きさに関係なく、`search` は通るベクトルだけと比べます。どの形の絞り込みでも、見つかった答えが `k` 個に届かないときは、通るものだけを総当たりして答え直すので、通るものを取りこぼしません (0.2.19 から。関数を渡した場合、そのときは全部のベクトルについて 1 回ずつ呼ばれます)。`search_exact(query, k, filter=...)` は、同じことを指定して行います。

### 追加・削除・詰め直し

```python
v.insert(5000, embeddings[0])   # 作った索引に足す (rerank > 0 が必要)
v.delete(5000)                  # 以後、結果に出なくなる。あれば True
v.compact()                     # 生きているベクトルだけで作り直し、場所を空ける
v.forget([7, 8])                # 完全に消す。あった件数を返す
```

`delete` は結果に出なくするだけで、ベクトルは `compact` までメモリにも、そのあと保存するファイルにも残ります。`forget` ならどちらにも残りません。たくさん消すときは 1 回にまとめて渡してください。`build_qg()` を使っている場合は、あとで呼び直します。前に保存したファイルには残っているので、保存し直して古いものは消してください。

書き換えは「`delete` してから `insert`」です。大量に足すときは、`insert` を繰り返すより、`add_many` してから作り直すほうが速いです。作った索引に `add` / `add_many` したあとは、次の `search` か `delete` が先に作り直します (警告が出ます)。ない番号や、消したことのある番号の `delete` は `False` です。

番号 (id) は 0 から 2**64 - 1 までの整数で、1 つの番号に 1 つのベクトルです。それ以外は `ValueError` になります。もうある番号を足すと、前のベクトルと置き換わります (あとで `delete` すれば残りません)。`search_many` は番号を int64 で返すので、2**63 以上の番号は `search` を使ってください。`k` は 0 以上の整数です (`k=0` は `[]`)。`close()` の後の `search`・`search_exact`・`add`・`add_many`・`insert`・`delete`・`save`・`build`・`compact`・`reserve` は `ValueError` になります。id の集まりとして渡す `filter` (set・list・配列) も同じ決まりです。True / False の並びは断ります (位置が id なら `np.flatnonzero(mask)` を渡してください)。

### 保存と読み込み (暗号化あり・なし)

```python
v.save("index.kv", key=b"a long secret")       # AES-256-CTR + AES-256-CMAC。key=None なら暗号化なし
w = KciVec.load("index.kv", key=b"a long secret", rerank=200)
```

- 鍵が違うとき、ファイルが壊れているか書き換えられているときは、`load` が `RuntimeError` になります。中身を読む前に、改ざんを見つける印を確かめます。
- `save` は、ファイルを書けないときに `RuntimeError` になります (0.2.26 までは `False` を返していました)。ファイルがディスクに書き終わってから戻るので、直後に電源が切れてもファイルを失いません (0.2.35 から)。Windows でも、日本語などどんな名前のフォルダにも保存できます (0.2.36 から)。鍵を渡した `load` は、暗号化されていないファイルを断ります (差し替えられたかもしれないため)。
- `load` は、作ったときの `rerank` を知りません。もう一度渡してください。
- 区分け方式も、量子化グラフも、ファイルに入ります。読み込めば、作り直さずに使えます。

### 速いグラフ (量子化グラフ)

```python
g = KciVec(dim=384, M=8, rerank=200)
g.add_many(ids, embeddings)
g.build()                     # 先にグラフ
g.build_qg(dims_per_code=2)   # 次に量子化グラフ。使うバイト数が返る
g.set_eps(0.1)                # 止め方 (3 節を参照)
hits = g.search(query, k=10, ef=30)
```

`insert`、`compact`、`build` を呼ぶと、量子化グラフは消えます。そのあとで `build_qg()` をもう一度呼んでください。

### メモリを小さくする

探すだけの索引 (あとから足したり消したりしない) なら、要らないものを手放せます。

```python
g.save("full.kv")   # 全部入りの索引。あとで足したり消したりするかもしれないときに
g.shrink()          # build() のあとに 1 回呼ぶだけで、いちばん小さい形になる
g.save("small.kv")  # 小さい索引。KciVec.load("small.kv") でそのまま戻る
hits = g.search(query, k=10, ef=100, rerank_n=100)
```

`shrink()` のあとにできるのは、探すことだけです。点は正確な値ではなく近い値で、ほとんど同じ点のものどうしは順が入れ替わることがあります。1 つずつ選びたいときは、次のように呼びます。

```python
g = KciVec.load("full.kv")   # 全部入りの索引 (量子化グラフつき) から始める
g.half_floats()     # 並べ直し用の float を、半分の大きさ (16 ビット) にする
g.search_only()     # 量子化グラフでの検索が読まないものを手放す
hits = g.search(query, k=10, ef=30, rerank_n=100)
```

- どれも元に戻せません。`shrink()` か `search_only()` のあとは、`insert`・`delete`・作り直しができません。要りそうなら、先に全部入りの索引を保存してください。`save()` は使えて、小さい索引を書き出します。前の版のライブラリでは、そのファイルを開けません。
- `search_only()` には、`build()` と `build_qg()` を済ませた索引が要ります。呼んだあとの `search` には `rerank_n` を渡します。
- `half_floats()` の代わりに `byte_floats()` を呼ぶと、さらに半分 (1 次元 1 バイト) になります。点は正確な値ではなく近い値になり、ごく近いものどうしの順が入れ替わることがあります。正解率 0.99 以上が要るときは `half_floats()` を使ってください。
- もう 1 つの道は `float_mmap(path)` です。float のベクトルをファイルに移し、メモリには索引だけを残します。

### 同じベクトルが何度も出るデータ

```python
d = KciVec(dim=384, rerank=200, dedup=True)   # 同じベクトルは 1 度だけ持ち、番号だけを並べて持つ
d.add_many(ids, embeddings)
d.build()
print(d.dup_stats())    # 同じ行がどれだけあるか: rows、groups、rows_in_groups、largest、distinct など
d.unique = True         # 探した結果を「違うベクトルごとに 1 件」にする (既定は、同じベクトルの番号も全部返す)
```

定型文や空の欄など、同じ文章がくり返し出るデータでは、同じベクトルが大量に並びます。`dedup=True` は、そのためのものです。

### 全部の点の「近い点の一覧」を作る (近傍グラフ)

検索は 1 つの質問に答えます。こちらは、入っている全部の点について、近い点を一度に出します。似たものをまとめる (クラスタリング)、2 次元の地図にする (UMAP・t-SNE)、ほぼ同じ文書を探す、仲間のいない点を探す、といった使い道のためのものです。

```python
import numpy as np
from kci_vec.neighbors import knn_graph

X = np.random.default_rng(0).standard_normal((2000, 64)).astype(np.float32)   # 自分のベクトル: float32 の [n, dim]
indices, distances = knn_graph(X, k=15)        # どちらも [n, 15]
# indices[i] は、行 i に近い 15 行の番号 (近い順)。distances[i] はその距離 (小さいほど近い)
```

- 距離は `metric="cosine"` (1 − コサイン。既定)、`"euclidean"` (`"l2"` も同じ)、`"sqeuclidean"` (ユークリッドの 2 乗)。
- 行そのものは答えに入りません。`include_self=True` で、先頭に自分 (距離 0) を入れた形になります (scikit-learn や UMAP が数える形)。
- まったく同じ行どうしは、互いに一番近い点として出ます (距離 0)。
- 何も指定しなければ、行数 × 行数 × 次元 が 20 兆まで (100 次元で 44 万行、400 次元で 22 万行) は取りこぼしのない答えです。それより大きいときはグラフをたどる方法になり、少し取りこぼします (glove-100 の 40 万行・k 15 をグラフで求めると、正解の 0.9965。開発者の計測)。`exact=True` で大きさによらず取りこぼしなし (時間は行数の 2 乗で増えます)、`exact=False, ef=...` で速さを優先できます。

自分の番号で入れた索引からは `KciVec.knn_graph` を使います (内積の索引もこちら)。

```python
from kci_vec import KciVec

g = KciVec(dim=64, rerank=200)
g.add_many(np.arange(2000) * 10, X)            # 番号は 0, 10, 20, ...
g.build()
own, neighbours, scores = g.knn_graph(k=10)    # int64 [n]、int64 [n, 10]、float32 [n, 10]
# 行 i は番号 own[i] の点。neighbours[i] はその近い 10 個の番号 (良い順)、scores[i] は search() と同じ点数
```

行の並びは索引の中の順で、入れた順とは限りません。必ず 1 つめの配列 (上の `own`) で対応を取ってください。消した番号の行はありません。近い点が k 個に足りない所は -1 / -inf (L2 は +inf) です。呼んでいるあいだは、ほかのスレッドから足したり消したりしないでください。

scikit-learn の部品として使うときは `KciVecTransformer` です (scikit-learn と scipy が要ります)。`KNeighborsTransformer(mode="distance")` を置く所にそのまま置けます。

```py
from kci_vec.neighbors import KciVecTransformer
from sklearn.manifold import Isomap
from sklearn.pipeline import make_pipeline

emb = make_pipeline(KciVecTransformer(n_neighbors=15, metric="euclidean"),
                    Isomap(n_neighbors=15, metric="precomputed")).fit_transform(X)
```

### 読むだけの索引を、複数のプロセスで共有する

```python
v.save_image("index.img")                 # 暗号化しない、読むだけの形で書き出す
r = KciVec.attach("index.img", rerank=200)   # 写しを作らずに開く。同じファイルを開いたプロセスどうしでメモリを共有する
hits = r.search(query, k=10)
```

- `attach` した索引は読むだけです。足す・消す・作り直すは、できません。
- このファイルは暗号化されません。暗号化して保存するなら `save(path, key)` を使ってください。
- 書き出した機械と同じ種類の機械で開きます。

### ユークリッド (L2) 距離と内積

```python
e = KciVec(dim=384, rerank=200, metric="l2")     # 点数は距離の 2 乗。小さい順に並ぶ
p = KciVec(dim=384, rerank=400, metric="ip")     # 点数は内積。大きい順に並ぶ。ベクトルの長さはそのまま使う
```

- ほかの関数は、コサインのときと同じに使えます。
- `max_norm` (既定は 0) は、索引が受け付けるベクトルの長さの上限です。0 なら、最初に作る前に足したベクトルから決めます。
  あとで、それより長いベクトルを `insert` すると失敗します。
- (0.2.22 から) `max_norm` が 0 の `l2` の索引から保存したファイルやイメージは、0.2.22 より前の版では読めません。
  前の版が書いたファイルは、今まで通り読めます。
- 内積では、`rerank` を大きめ (400 以上) にしてください。

---

## 3. KciVec の関数一覧

### `KciVec(dim, M=16, efc=200, rerank=200, metric="cosine", max_norm=0.0, centre=False, dedup=False)`

| 引数 | 意味 |
|---|---|
| `dim` | ベクトルの長さ |
| `M`、`efc` | グラフを作るときの設定。1 点あたりのつながりの数と、作るときの探す幅。16 / 200 が無難な既定です |
| `rerank` | 既定は 200。float のベクトルを持ち、検索のたびに上位 200 件の候補を正確に比べ直す。`build_lists`、`insert`、`compact` に必要。`rerank=0` にすると 1 バイトの行だけを持つ (メモリは 1 次元あたり 5 バイト → 1 バイト、取りこぼしは増える。答えが行を取りこぼすことがあり、最初の検索が 1 回だけ `RuntimeWarning` で知らせる)。0.2.16 までの既定は 0 でした |

何も指定しない `search` は、取りこぼしをしません (0.2.23 から、索引の大きさに関係なく。0.2.22 までは「件数 × 次元」が 1,000 万以下のときだけでした)。索引が作ってあり、float のベクトルを持っていれば、答えは正確な上位 `k` 件です (`ef`・`nprobe`・`rerank_n` は使われません)。`filter` をつけたときは、通る番号のベクトルの中での正確な上位 `k` 件です。そのぶん時間が掛かり、時間は件数に比例して増えます。8 コアのノート PC で、1,024 次元 20 万件なら 1 問およそ 3 ミリ秒、300 万件ならおよそ 34 ミリ秒でした (グラフは 0.5 ミリ秒と 4.6 ミリ秒で、本当の上位のいくつかを取りこぼします)。速さを選ぶには: `method="graph"` / `"lists"` で索引の探し方になります。`v.exact_cells = 0` で常に索引の探し方、`v.exact_cells = 10_000_000` で 0.2.22 と同じ動きです。「件数 × 次元」が 4,000 万を超える索引では、正確な答えに全コアを使います (`v.exact_threads` で数を決められます)。また、その大きさでは、`ef`・`nprobe`・`rerank_n` を渡したとき、`choose_method()` を呼んだあとは、索引の探し方で答えます。区分け方式や量子化グラフを作っただけでは答え方は変わりません (0.2.27 から。それまでは、`build_lists()` のあとの `search()` がその大きさで区分け方式で探し、行を取りこぼすことがありました) (0.2.24 から、関数で渡した `filter` も正確に答えます。関数は、外せないベクトルについてだけ呼ばれます)。`half_floats()` の索引も、16 ビットの写しで同じように答えます。float を持たない索引 (`rerank=0`) は、「件数 × 次元」が 1,000 万以下なら入っている 1 バイトの行すべてと比べ、それを超えるとグラフで探します。どちらも正確ではありません (`search_exact` は 1 回だけ警告します)。cosine の索引では、すべて 0 の質問を断ります (`ValueError`。向きがないため)。

文章の埋め込みのようなベクトルでは、`build` が、正確な答えを速くするためのデータを用意します (メモリは 1 件あたり `m` + 8 バイト増える。`m` は次元の 3/8 まで)。先にどれだけ役に立つかを測って `m` を決め、役に立たないときと小さい索引では何も作りません。`save` はそのデータをファイルに書き、`load` は、それを持たないファイルに対して作ります (読み込みが数秒延びることがあります。`load(..., exact_short=0)` で作りません)。`build` の前に `v.auto_exact_short = 0` とすると作りません。`exact_short()` で自分で作ることもできます。

索引の探し方は、自分に要る探す幅を測ります (0.2.19 から。`build` が測るのは「件数 × 次元」が 4,000 万を超える索引)。`build` の最後に、入っているベクトルの一部を質問にして総当たりの答えと比べ、`ef` 200 / 400 / 800 / 1600 / 3200 のうち、本当の上位 10 件の 98 % を見つけられる一番狭い幅を `search` の既定にします (どれも届かなければ一番広い幅)。正確に比べ直す候補の数も、200 件で足りないときは一緒に決めます。そのため、何も指定しない `search` は、幅が要るデータでは広く (遅く) なり、要らないデータでは変わりません。結果は `save` / `load` で保たれます。一番広い設定でも 97 % に届かないとき、グラフの検索でたどり着けない行が残ったときは、`build` が警告を出します。測るのに使うのは入っているベクトルです。質問がそれと違う種類のとき (画像のベクトルを文章で探す、内積のデータの多く) は、質問をいくつか `calibrate(queries=...)` に渡してください。自分で渡した `ef` や `rerank_n` は、そのまま使われます。`build` の前に `v.auto_ef = False` とすると、測りません。
| `metric` | `"cosine"`、`"l2"`、`"ip"` (内積) |
| `max_norm` | `l2` と `ip` で、ベクトルの長さの上限。0 = 自動 |
| `centre` | `ip` だけ。ベクトルの平均を引いてから索引に入れる。順位は変わらない |
| `dedup` | 同じベクトルを 1 度だけ持つ |

### 足す

| 関数 | |
|---|---|
| `add(id, vec)` | 1 件 (float32、長さ `dim`) |
| `add_many(ids, mat)` | まとめて。`mat` は [n, dim] |
| `reserve(n)` | 先に `n` 件分の場所を取る |

### 作る

| 関数 | |
|---|---|
| `build(threads=0, fast=False, graph=True)` | グラフを作る。0 = 全コア。かかった秒数を返す。区分け方式を作ってあると消えるので、両方使うなら**グラフを先に**作る。`fast=True` は、作る時間を優先した作り方。`graph=False` は、グラフを作らず、正確な答えに要るものだけを用意する。作る時間がずっと短く、何も指定しない `search` の答えは同じ。`insert`・`delete`・`forget`・`compact`・`save`・`load` は普通に使える。グラフを使うもの (`method='graph'`、`build_qg`、`calibrate`、`save_image`) は、普通の `build()` をするまで断る。この版より前の版は、この索引を保存したファイルを読まずに断る |
| `build_qg(dims_per_code=1, threads=0, code_dims=0, gate_dims=0, residual=False)` | 量子化グラフを作る (`build` か `load` のあと)。`dims_per_code` は 1 = 細かい、2 = 大きさが半分。使うバイト数を返す。残りの 3 つは、次元の高いデータで索引を小さくするための設定 (下を参照) |
| `build_lists(nlist=0, soar=0.0, threads=0, nprobe=None, ...)` | 区分け方式を作る。`nlist` 0 = 自動。`soar` 1.5 で、各ベクトルを 2 つ目のかたまりにも入れる。`nprobe` は探すときの既定値で、ここで渡すと `search()` は区分け方式で探す。何も渡さなければ、`search()` は取りこぼしのない答え (全行と比べる。大きな表では遅い)。区分け方式で探す (速いが、行を取りこぼすことがある) には、ここか `search()` に `nprobe` を渡すか、`choose_method()` を呼ぶ。残りの引数は 0 = 自動 |

| `calibrate(k=10, target=0.98, samples=128, threads=0, queries=None)` | この索引に要る探す幅を測り、`search` の既定にする (上の説明。「件数 × 次元」が 4,000 万を超える索引では `build` が呼ぶ)。`queries`: 入っているベクトルの代わりに使う、自分の質問 (8 個以上)。`(ef, 本当の上位 k 件のうち見つかった割合)` を返す。結果は `default_ef()`、`default_rerank()`、`calibrated_recall` で読める |
| `judge(k=10, target=0.99, samples=4096, queries=None)` | (0.2.20 から) 質問ごとに探す幅を索引に決めさせる。呼んだあとは、`ef` を指定しない `search` が、少しで足りる質問には少ない手間で答える。`ef` を指定した検索は変わらない。`k`: 検索で求める件数 (2〜64)。`queries`: 入っているベクトルの代わりに使う、自分の質問 (200 個以上)。`(使うかどうか, 効き目)` を返す。使うかどうかが False のときは、この索引では効かないと測ったということで、`search` は元のまま。絞り込みなしのグラフの検索、`cosine` と `l2` が対象。保存されないので、`load` や `build` のあとは呼び直す。`judge(samples=0)` で止める |
| `choose_method(k=10, target=0.98, queries=None, samples=1000, nlist=0, threads=0)` | (0.2.20 から) グラフと区分け方式のどちらがこのデータに合うかを測り、`method` を指定しない `search` がそれを使うようにする。区分け方式がまだ無ければ作り、見本を両方の方式で探して正確な答えと比べ、`target` (本当の上位 `k` 件のうち見つかる割合) に届く設定のうち速いほうを残す。`method` と、`graph`・`lists` それぞれの設定・見つかった割合・1 問あたりのミリ秒が入った dict を返す。時間はその機械・1 スレッドで測るので、ほかの仕事が動いていないときに呼ぶ。見本は、`queries` を渡さなければ入っているベクトル。自分の質問を渡したほうが、実際に近い結果になる。保存されないので、`load` のあとは呼び直す |

`build_qg` の、索引を小さくする設定 (次元が 384 以上のデータ向け):

- `code_dims`: 符号を、ベクトルの主な方向の上位 `code_dims` 個だけから作る (偶数、8 〜 `dim` − 1)。
- `gate_dims`: `code_dims` と一緒に使う。符号をさらに短くする (偶数、8 〜 `code_dims`)。
- `residual=True`: `code_dims` と一緒に使う。メモリをいちばん小さくする形。`dims_per_code` は使われない。

どの値が合うかはデータによります。recall を測りながら決めてください。

### 探し方の設定 (変えるまで続く)

| 関数 | |
|---|---|
| `set_eps(eps)` | グラフ方式の止め方。0 = 使わない (既定)。0 より大きいと、結果の集まりを `ef` 件に保ち、今の境目から (1 + eps) 倍以内に候補がある間だけ探し続ける。小さい `ef` (k 〜 3k) と組み合わせる |
| `set_probe_gap(gap, min_probe=8)` | 区分け方式: 上位 `nprobe` 個のかたまりのうち、いちばん近いものとの点数の差が `gap` 以内のものだけを調べる (少なくとも `min_probe` 個)。0 = 使わない |
| `set_rerank("float" \| "int8")` | 区分け方式: 候補の並べ直しに float (正確、既定) を使うか、int8 (4 分の 1 の大きさ) を使うか。グラフ方式では、代わりに `search` に `rerank_n=0` を渡す |
| `set_qg_exact(on=True)` | 量子化グラフ: 見積もりを通った候補を、結果に入れる前にもう一段確かめる。次元の高いデータで試す。既定は使わない |
| `set_qg_slack(slack=0.005)` | `set_qg_exact` と一緒に: 見積もりが境目を `slack` まで越えた候補も確かめる。0 = 使わない (既定)、0.1 まで |
| `set_qg_stop(n=0)` | `set_qg_exact` と一緒に: 次の候補が、見つけた中の `n` 番目より遠くなったら探すのを終える (`n` は `ef` より小さく)。0 = 使わない (既定) |
| `set_rerank_band(band=16)` | `set_qg_exact` と一緒に: 正確な読み直しを k 位の前後 `band` 位の候補だけにする。0 = 使わない (既定)、64 まで、`k > band` のときに効く |
| `unique = True` | `dedup=True` の索引で、結果を「違うベクトルごとに 1 件」にする |

### 探す

| 関数 | |
|---|---|
| `search(query, k=10, ef=None, nprobe=None, rerank_n=None, filter=None, method="auto")` | 上位 `k` 件を `[(id, score)]` で返す。`method` は `"auto"` (上の節のとおり正確な答え。そうでないときは、区分け方式があればそれ、なければグラフ)、`"lists"`、`"graph"`。索引の探し方の既定は、`ef` = 測った幅、なければ max(k, 100)。`nprobe` = 32、`rerank_n` = `rerank` |
| `search_within(query, score, filter=None, limit=None, band=0.1, min_score=None)` | (0.2.37) `score` より近い行を全部、近い順に。取りこぼしなし (cosine・ip は点が `score` 以上、l2 は距離の 2 乗が `score` 以下)。`score="auto"` (cosine) は点がいちばん大きく落ちる所を線にする。正確な答えには浮動小数が要る |
| `search_many(queries, k=10, **kw)` | 多くの質問を順に探す。`(ids, scores)` の配列を返す |
| `search_exact(query, k=10, threads=0, filter=None)` | 正確な答えを出す (取りこぼしなし)。recall の確かめや、取りこぼしが許されないときに。出せない索引では `RuntimeError` |
| `score_exact(query, vectors)` | (0.2.25) 索引に入っていないベクトルに、`search_exact` が付けるはずの点数を付ける。索引の中にあるベクトルを渡すと、`search_exact` が返す点数とまったく同じになる。ほかに置いてあるベクトルを答えに合わせるときに。float を残した索引で使える |
| `knn_graph(k=10, exact=None, ef=None, threads=0)` | (0.2.26) 入っている全部の番号について、近い `k` 個を出す。`(ids, neighbours, scores)` の配列を返す。行列をそのまま渡すなら `kci_vec.neighbors.knn_graph(X, k=15)` |
| `exact_short(m=0, threads=0)` | 正確な答えを速くするデータを自分で作る (上の説明)。0 から 1 の数を返す。0.8 くらいから上なら、そのデータに向いている。`exact_short(-1)` で捨てる。`m` が 0 なら次元 / 4。持っている `m` は `exact_short_m` で分かる (0 = 持っていない) |

### 変える・保存する・そのほか

| 関数 | |
|---|---|
| `insert(id, vec)` | 作った索引に足す。`rerank` が無いと `RuntimeError` |
| `delete(id)` | その番号があれば `True`。ない番号、消したことのある番号は `False` |
| `compact()` | 生きているベクトルだけで作り直す。その件数を返す |
| `forget(ids)` | 番号 1 つか一覧を、メモリからも、このあと保存するファイルからも消す。作り直しはしない。あった件数を返す |
| `save(path, key=None)` / `KciVec.load(path, key=None, rerank=100)` | 2 節を参照 |
| `save_image(path)` / `KciVec.attach(path, rerank=100)` | 2 節を参照 |
| `shrink()`、`half_floats()`、`byte_floats()`、`search_only()`、`float_mmap(path)` | 2 節「メモリを小さくする」を参照 |
| `dup_stats()` | 同じ行がどれだけあるかの数字 |
| `plain_bytes()` | メモリ上の大きさを種類ごとに: `codes`、`floats`、`derived`、`graph`、`ids`、`total` |
| `count`、`is_built()`、`has_lists`、`close()` | |

エラーは 2 種類です。ライブラリが断ったか失敗したときは `RuntimeError`、引数がおかしいときは `ValueError` です。

### 質問の見本から学ぶ (実験的)

質問とデータの性質が大きく違うとき (質問は文章、データは画像、など) のための関数です。実際の質問の見本と、その正解を渡して使います。
実験的な機能で、引数は変わることがあります。

| 関数 | |
|---|---|
| `learn(queries, answers, nclusters=0, list_cap=0, threads=0, pack=False)` | 質問の見本 [nq, dim] と、それぞれの正解の番号 [nq, 件数] から学ぶ。作った索引と `rerank > 0` が要る。答えがどれだけ一部のベクトルに集まっているかの割合を返す。`build` と `compact` で消え、保存されない |
| `search_learned(query, k=10, nclusters=4, per_list=1000, ef=0, ...)` | 学んだものを使って探す。`ef` が 0 より大きいと、グラフでの検索と組み合わせる |
| `vote_set(answers)`、`vote_short(ids, rows)`、`search_voted(query, voters, k=10, ...)` | 答えが一部に集まらないデータ向けの別の形 |
| `bridge(queries, answers, k=0, ef=0, per_node=0, passes=2, threads=0)` | 入れたベクトルと種類の違う質問 (文章で画像を探すなど) のために: 質問の見本 [nq, dim] と、それぞれの本当の答えの番号 [nq, 件数] (近い順) を渡すと、探して取りこぼした答えへの枝がグラフに足される。cosine の索引で、`build()` のあとに呼ぶ。呼んだあと `build_qg()` をもう一度。索引と一緒に保存される。`build` と `compact` は枝なしのグラフを作り直す。足した枝の数を返す |

---

## 4. 単語の検索と合わせる

文章のまま渡す `TextIndex` (1 節) は、これを中でやっています。自分でベクトルを用意している場合は、次の部品を組み合わせます。

```python
from kci_vec.hybrid import BM25Index, hybrid_search

texts = ["KX-204B の請求書を再発行する手順", "会議室の予約は社内カレンダーから", "経費の精算は月末締め"]
tv = KciVec(dim=384, rerank=50); tv.add_many([0, 1, 2], embeddings[:3]); tv.build()

bm = BM25Index()
for i, text in enumerate(texts):
    bm.add(i, text)                    # ベクトルと同じ番号で
hits = hybrid_search(tv, bm, embeddings[0], "KX-204B 請求書", k=2)
# [(id, 合わせた点数, ベクトル側の順位, 単語側の順位)] を良い順に。見つからなかった側の順位は None
bm.save("index.bm25.json"); bm = BM25Index.load("index.bm25.json")
```

- 埋め込みでは拾いにくい型番・名前・数字を、単語の側が拾います。
- 日本語・中国語・韓国語は 2 文字ずつに区切るので、辞書は要りません。
- `BM25Index` が書き出すのは、ただの JSON です。文章が機密なら、このファイルは自分で暗号化して保管してください。

`kci_vec.sparse.KciSparse` は、単語ごとの重みを持つベクトル (疎ベクトル) のための索引です。暗号化した保存もできます。
`TextIndex` の単語の側は、これを使っています。じかに使う場合の引数は、`clients/python/kci_vec/sparse.py` の説明をご覧ください。

---

## 5. 始めるときの設定

ここに書いたのは出発点です。いちばん良い値は、データによって違います。
自分の質問を数百件用意し、`search_exact` の答えと比べて recall を測りながら、値を振って探してください。

| 目的 | まずこれで | 次に振る値 |
|---|---|---|
| 簡単に、小さい索引で | `build()`、`search(ef=100)` | `ef` 50 〜 800 |
| 速いグラフ、次元の低いデータ (100 次元くらい) | `M=32`、`build()`、`build_qg(1)`、`set_eps(0.1)`、`ef=30` | `eps` 0.05 〜 0.25、`ef` 20 〜 50。 L2 の索引 (`metric="l2"`) では `eps` をこの半分から始める (同じ `eps` でも約 2 倍遠くまで探すため)。 |
| 速いグラフ、文章の埋め込み (384 次元以上) | `M=8`、`build()`、`build_qg(2)`、`set_eps(0.05)`、`ef=150` | `eps` 0 〜 0.1、`ef` 100 〜 400。recall 0.99 なら `M=16` |
| 区分け方式 | `build_lists()`、`search(nprobe=64, rerank_n=200)` | `nprobe` 8 〜 512、`rerank_n` 50 〜 800 |
| 区分け方式をもっと速く | `set_probe_gap(0.25)` を足す | `gap` 0.15 〜 0.35 |
| メモリをいちばん少なく (探すだけ) | `build()`、`shrink()` | `low_bits` |
| メモリを少なく (足す・消すもする) | `build()`、`build_lists()`、最後に `float_mmap(path)` | |

`ef`、`eps`、`nprobe`、`rerank_n` を大きくすると、recall は上がり、1 秒あたりに答えられる質問の数は減ります。
上位 100 件を取る (`k=100`) ときは、上位 10 件のときより大きい `ef` が要ります。

---

## 6. 守る決まり

- **書く人は一度に 1 人。** 探している最中の索引に、追加・挿入・削除・詰め直し・作り直しをしないでください。
- **スレッド。**
  - Python では、1 つの `KciVec` や `KciSparse` を複数のスレッドから同時に探せます (スレッドごとに作業場所を持ちます)。書き換え
    (`add`・`insert`・`delete`・`build`・`compact`・`save` など) は、ほかに探しているものがない間にしてください。
  - `TextIndex` も、組み込みの `CharBM25` なら同じです。密や SPLADE のモデルを使うときは、そのモデルの部品が複数のスレッドから呼べるかにもよります (確かめていません)。
  - C では、スレッドごとに `KciVecSearcher` を 1 つ作ります。作り終えて変えていない索引なら、複数の searcher が同時に動けます。
- **作る順番。** `build()` が先で、`build_lists()` と `build_qg()` はあとです。あとから `build()` を呼ぶと、両方とも消えます。
- **量子化グラフ。** `insert`、`compact`、`build` で消えます。そのあとで `build_qg()` をもう一度呼んでください。
- **元に戻せない操作。** `shrink()`、`half_floats()`、`byte_floats()`、`search_only()`、`float_mmap()` のあとは、作り直しや変更ができなくなるものがあります。要るものは先に作り、全部入りの索引を先に保存してください。
- **保存したファイルの鍵。** 鍵をなくすと、ファイルは開けません。鍵を取り戻す方法はありません。
- **動く環境。**
  - 配っている部品 (wheel): AVX2 のある Linux x86-64 (AVX-512 があれば使う)、Linux arm64 (64 ビットの ARM ならどれでも。0.2.33 から)、AVX2 のある Windows x86-64、macOS (Apple シリコン、AVX2 のある Intel の Mac)。
  - ソースからなら、ほかの ARM64 の機械でも組み立てられます。

---

## 7. C の API

```c
#include "kci_vec.h"

KciVec *v = kci_vec_new(dim, 16, 200);                  /* dim, M, efConstruction */
kci_vec_keep_float(v, 1);                               /* add より前に: 並べ直しと区分け方式のために float を持つ */
for (...) kci_vec_add(v, id, vec);                      /* float32[dim]。中で長さ 1 にそろえる */
kci_vec_build(v, 0, NULL);                              /* グラフ、全コア */

KciVecSearcher *s = kci_vec_searcher_new(v);            /* スレッドごとに 1 つ。質問をまたいで使い回す */
int n = kci_vec_search_rerank(s, query, 10, 100, 200, ids, scores);   /* k, ef, rerank_n */

kci_vec_save(v, "index.kv", key, keylen);               /* key が NULL でなければ暗号化 */
kci_vec_searcher_free(s);
kci_vec_free(v);
```

一通り動く例は、リポジトリの `example_kci_vec.c` にあります。

戻り値:
- 成功すると、件数か 0 を返します。
- 失敗すると負の数を返します。ふつうは `-1` です。2 つ目の理由 (「float が無い」など) を説明してある関数では `-2` もあります。
- `kci_vec_new`、`kci_vec_load`、`kci_vec_attach` は、失敗すると `NULL` を返します。

| 分類 | 関数 |
|---|---|
| 作る・足す | `kci_vec_new`、`kci_vec_new_l2`、`kci_vec_new_ip`、`kci_vec_free`、`kci_vec_reserve`、`kci_vec_add`、`kci_vec_add_i8`、`kci_vec_keep_float`、`kci_vec_set_params`、`kci_vec_set_dedup`、`kci_vec_set_ip_centre` |
| グラフ | `kci_vec_build`、`kci_vec_build_fast`、`kci_vec_build_exact` (グラフなし。`kci_vec_search_exact` だけ使うとき)、`kci_vec_search` (たまに探すとき)、`kci_vec_searcher_new` / `_free`、`kci_vec_search_r`、`kci_vec_search_rerank`、`kci_vec_search_filtered`、`kci_vec_searcher_set_eps`、`kci_vec_searcher_set_unique` |
| 量子化グラフ | `kci_vec_build_qg`、`kci_vec_build_qg_ex`、`kci_vec_build_qg_gate`、`kci_vec_build_qg_res`、`kci_vec_qg_bytes`、`kci_vec_searcher_set_qg`、`kci_vec_searcher_set_qg_exact`、`kci_vec_searcher_set_qg_slack`、`kci_vec_searcher_set_qg_stop`、`kci_vec_searcher_set_rerank_band` |
| 区分け方式 | `kci_vec_build_ivf`、`kci_vec_build_ivf_ex`、`kci_vec_build_ivf_p` (すべての設定)、`kci_vec_set_ivf_codes`、`kci_vec_set_ivf_training`、`kci_vec_search_ivf`、`kci_vec_search_ivf_filtered`、`kci_vec_searcher_set_probe_gap`、`kci_vec_searcher_set_rerank_int8` |
| 正確な答え | `kci_vec_search_exact`、`kci_vec_search_exact_filtered`、`kci_vec_score_exact` (0.2.25)、`kci_vec_filter_id_bits`、`kci_vec_set_exact` / `kci_vec_get_exact` (on にすると `kci_vec_search`・`_search_r`・`_search_rerank`・`_search_filtered`、0.2.24 からは `_search_ivf`・`_search_ivf_filtered`・`_search_learned`・`_search_voted`・`_search_voted_short` も正確な答えを返す。off (既定) は索引の探し方)、`kci_vec_exact_by_proof`、`kci_vec_exact_short`、`kci_vec_exact_short_if`、`kci_vec_exact_short_m` |
| 全部の点の近い点の一覧 | `kci_vec_knn_graph` (0.2.26。幅 0 = 既定の 3200、負の値 = 取りこぼしなし) |
| 探す幅 | `kci_vec_calibrate`、`kci_vec_calibrate_queries`、`kci_vec_default_ef`、`kci_vec_default_rerank`、`kci_vec_set_default_ef` (`kci_vec_search_rerank` / `kci_vec_search_filtered` は `ef` に 0 を渡すと測った幅を使う)、`kci_vec_judge`、`kci_vec_judge_queries`、`kci_vec_judged`、`kci_vec_judge_off`、`kci_vec_graph_recall`、`kci_vec_unreached`、`kci_vec_searcher_set_filter_fill` |
| 変える | `kci_vec_insert`、`kci_vec_delete`、`kci_vec_forget` (そのベクトルの跡をすべて消す)、`kci_vec_compact`、`kci_vec_squeeze` |
| float | `kci_vec_half_floats`、`kci_vec_byte_floats`、`kci_vec_float_mmap`、`kci_vec_set_float_source` (並べ直しのときに、自分の保管先から float を取ってくる)、`kci_vec_set_float`、`kci_vec_get_float`、`kci_vec_row_id` (その行のベクトルの id) |
| 保存・読み込み | `kci_vec_save`、`kci_vec_load`、`kci_vec_save_ex` / `kci_vec_load_ex` (`KCI_VEC_SAVE_NO_FLOAT`、`KCI_VEC_SAVE_RAW_KEY`) |
| 読むだけの共有 | `kci_vec_image_save`、`kci_vec_attach`、`kci_vec_attach_mem`、`kci_vec_thaw` |
| 探すだけの索引 | `kci_vec_search_only` |
| 質問の見本から学ぶ (実験的) | `kci_vec_bridge`、`kci_vec_learn`、`kci_vec_learn_pack`、`kci_vec_has_learned`、`kci_vec_search_learned`、`kci_vec_searcher_set_learned_seeds` / `_pages` / `_hot`、`kci_vec_vote_set`、`kci_vec_vote_short`、`kci_vec_search_voted`、`kci_vec_search_voted_short` |
| メモリ | `kci_vec_protect` (ベクトルの置き場をコアダンプとスワップに出さないよう OS に頼む。できる範囲で)、`kci_vec_plain_bytes` |
| 情報 | `kci_vec_count`、`kci_vec_dim`、`kci_vec_is_built`、`kci_vec_metric`、`kci_vec_is_l2`、`kci_vec_dup_stats` |

引数、戻り値、条件の説明は、`kci_vec.h` の宣言の上のコメントにあります (並んだいくつかの関数は、まとめて 1 つの説明になっています)。
単語の側の索引 (`kci_sparse.c` / `kci_sparse.h`) も、同じ形で C から使えます。例は `example_hybrid.c` です。

---

## 8. PostgreSQL

PostgreSQL の中から呼ぶための拡張が、`pg/` にあります (試作)。組み立て方と使い方は、`pg/README.md` をご覧ください。
