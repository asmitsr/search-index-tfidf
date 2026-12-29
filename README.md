# Search Index Service — Inverted Index with TF-IDF

A small full-text search service built with only the Python 3 standard library
and SQLite. It indexes documents into an **inverted index** (term → documents)
and ranks matches with **TF-IDF**, the classic mechanism behind search engines.

> Note: this is an original fill-in topic in a 30-project backend/system-design
> series (some source slides were missing), written from scratch.

## The system-design lesson

Scanning every document for every query is O(corpus). An inverted index flips
the data around at write time — for each term, store the list of documents
containing it (its *postings list*) — so a query only touches documents that
actually contain the query terms. Ranking then needs two signals:

- **TF (term frequency):** how often the term appears in this document.
  Title hits count ×3, because a title match is a stronger relevance signal.
- **IDF (inverse document frequency):** how rare the term is across the
  corpus. A term in every document ("the", "data") says almost nothing; a
  rare term is a strong signal.

Score per document = Σ over matched terms of `(1 + ln tf) · ln(1 + N/df)`,
where `N` is the document count and `df` the number of documents containing
the term. The `1 + ln tf` form dampens keyword stuffing: the 100th repetition
adds far less than the 2nd. Ties break deterministically by document id.

## Architecture

```
                POST /documents                GET /search?q=...
                      |                              |
                      v                              v
              +----------------+            +------------------+
              |   tokenize     |            |    tokenize      |
              | lower, [a-z0-9]|            |  (same pipeline) |
              | len>=2, stop-  |            +--------+---------+
              | words removed  |                     |
              +-------+--------+                     v
                      |                     look up postings
                      v                     for query terms only
              +----------------+                     |
              |  SQLite (WAL)  |<--------------------+
              |                |   score TF-IDF, AND/OR filter,
              |  documents     |   sort desc, paginate
              |  postings      |
              |  (term,doc,tf) |
              +----------------+
   upsert/delete rewrite one document's postings in ONE transaction
   (thread lock + WAL; re-indexing never duplicates postings)
```

- **Tokenization** (identical at index and query time): lowercase, split on
  non-alphanumerics, drop tokens shorter than 2 characters and a small
  English stopword list.
- **Upsert** deletes the document's old postings and inserts the new ones in a
  single transaction, so search never sees a half-indexed document.
- **Delete** relies on `ON DELETE CASCADE` from postings to documents, in the
  same transaction.
- **Concurrency:** one lock around the shared SQLite connection (WAL mode),
  threaded HTTP server.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check → `{"status": "ok"}` |
| `POST` | `/documents` | Index/upsert `{id, title, body}` → 201 created, 200 updated |
| `GET` | `/documents/{id}` | Fetch one document (404 if unknown) |
| `DELETE` | `/documents/{id}` | Delete document + postings (404 if unknown) |
| `GET` | `/search?q=&mode=and\|or&limit=&offset=` | Ranked search (default `mode=and`, `limit=10`, max 100) |
| `GET` | `/stats` | Document count, distinct term count, posting count, avg doc length |

Validation returns `400 {"error": "..."}` for: missing/oversized fields
(title ≤ 500 chars, body ≤ 20,000), malformed id, bad `mode`/`limit`/`offset`,
and empty or stopword-only queries (e.g. `q=the`).

## Run

```bash
python3 app.py            # PORT env (default 8019), DB_PATH env (default search_index.db)
```

```bash
curl -X POST localhost:8019/documents -H 'Content-Type: application/json' \
  -d '{"id":"d1","title":"Python search","body":"python indexing basics"}'
curl -X POST localhost:8019/documents -H 'Content-Type: application/json' \
  -d '{"id":"d2","title":"Cooking rice","body":"rice water salt"}'

curl 'localhost:8019/search?q=python+indexing'            # AND (default)
curl 'localhost:8019/search?q=python+rice&mode=or&limit=5&offset=0'
curl localhost:8019/documents/d1
curl localhost:8019/stats
curl -X DELETE localhost:8019/documents/d1
curl localhost:8019/health
```

Search response:

```json
{"query": "python indexing", "mode": "and", "total": 1, "limit": 10, "offset": 0,
 "results": [{"id": "d1", "title": "Python search", "score": 3.296,
              "matched_terms": ["indexing", "python"]}]}
```

## Test

```bash
python3 -m unittest -v
```

Tests cover tokenization, title weighting, AND/OR modes, IDF rarity ranking,
atomic re-indexing without duplicate postings, delete cascade, pagination with
total count, deterministic tie-breaking, validation, concurrent upserts, and
the HTTP layer end to end (temp SQLite DB, ephemeral port).

## Production scaling — honest notes

This project does **not** use Elasticsearch, Redis, PostgreSQL, or any
external service — it is one Python process and one SQLite file. That is fine
for thousands of documents and a single writer. At production scale you would:

- **Shard the index** by document id (or term) across nodes; each shard ranks
  locally, a coordinator merges top-k results. IDF then needs global `df`
  statistics, usually approximated per shard.
- **Use a real search engine** (Elasticsearch/OpenSearch/Lucene) for segment
  merging, compression of postings lists (delta + varint encoding), stemming,
  synonyms, phrase/proximity queries, and BM25 ranking — the modern successor
  to plain TF-IDF.
- **Separate write and read paths:** index asynchronously via a queue so
  document writes don't block on tokenization; serve reads from replicas.
- **Cache hot queries** and precompute IDF, which changes only as the corpus
  grows; add typo tolerance (fuzzy matching) and highlighting.
- Move document storage to a proper database/object store, keeping the index
  as a derived, rebuildable view of the source data.
