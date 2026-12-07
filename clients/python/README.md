# kci-vec (Python)

Embedded Python binding for the kci_vec vector engine — in-process, no server, nothing
leaves the machine. Two ways to search (an int8 HNSW graph, and partitioned lists with
4-bit table lookup), exact or int8 re-rank, metadata filters, incremental updates, and
snapshots encrypted at rest (AES-256-CTR + AES-256-CMAC).

```sh
pip install .          # compiles the C engine into the wheel (needs gcc/clang; set CC to override)
```
```python
from kci_vec import KciVec
import numpy as np
v = KciVec(dim=384, rerank=100)          # keep the floats: exact re-rank, inserts, and the lists need them
v.add_many(ids, embeddings)              # float32 [n, dim]; ids are your own uint64 keys
v.build_lists()                          # the fast path (nlist = 2*sqrt(n)); v.build() builds the graph instead
v.search(query_vec, k=5)                 # [(id, cosine), ...] best first; exact unless nprobe is given
v.search(query_vec, k=5, nprobe=64, rerank_n=200)        # more lists / longer shortlist = higher recall
v.search(query_vec, k=5, filter={12, 57, 901})           # only these ids (metadata, ACL); or filter=lambda id: ...
ids, scores = v.search_many(queries, k=5)                # [nq, k] arrays
own, nbrs, sc = v.knn_graph(k=10)                        # the 10 nearest ids of every id (kci_vec.neighbors: from a matrix, scikit-learn)
v.set_rerank("int8")                      # 1/4 of the re-rank bytes; fine for text embeddings at k=100, not for CLIP
v.insert(new_id, vec); v.delete(old_id); v.compact()
v.save("index.kv", key=b"secret")        # encrypted + authenticated; wrong key or altered file -> load raises
w = KciVec.load("index.kv", key=b"secret")
```

- `search(..., method="graph")` forces the graph (`ef` controls recall there); `"lists"` the lists; `"auto"` picks the lists when built.
- `build_lists(soar=1.5)` puts every vector in a second list (SOAR): helps at high recall on 384+ dims, costs memory; measure.
- Hybrid search (`kci_vec.hybrid`): a small BM25 word index over the same chunks (Latin words, Japanese as
  character bigrams — no analyser needed) fused with the vector ranking by reciprocal rank, so exact codes,
  names and numbers are found too:
  ```python
  from kci_vec.hybrid import BM25Index, hybrid_search
  bm = BM25Index(); bm.add(i, text) ...; bm.save("index.bm25.json")
  hybrid_search(v, bm, query_vec, "KX-204B invoice", k=5, filter=allowed)   # [(id, fused, vec_rank, word_rank)]
  ```
- Texts instead of vectors (`kci_vec.text.TextIndex`, experimental): hand over texts and ask in words; fields beside the
  texts (`where=`), ids as strings, your own vectors with texts (`dense="vectors"`). Parts for LangChain
  (`kci_vec.langchain.KciVecStore`) and LlamaIndex (`kci_vec.llamaindex.KciVecVectorStore`). Code written for
  Chroma or faiss runs by changing the import: `from kci_vec import chroma as chromadb`, `from kci_vec import faiss`.
- Without writing code: `kci-vec add my_index my_folder` puts the files of a folder in (text, Word, PowerPoint, Excel;
  PDF with `pypdf`), `kci-vec search my_index "paid leave days"` asks. The same as `python -m kci_vec`.
- Tests without a model: `KCI_VEC_LIB=/path/libkci_vec.so python clients/python/test_smoke.py`, `test_hybrid.py`.

Full guide: [docs/API.md](https://github.com/KimYuki3/kci-vec-src/blob/main/docs/API.md) (日本語: [docs/API_ja.md](https://github.com/KimYuki3/kci-vec-src/blob/main/docs/API_ja.md)). Benchmark numbers: the [README of the source repository](https://github.com/KimYuki3/kci-vec-src#readme).
