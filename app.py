"""Search index service: inverted index with TF-IDF ranking (stdlib + SQLite)."""
import json
import math
import os
import re
import sqlite3
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "with",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
TITLE_WEIGHT = 3
MAX_TITLE, MAX_BODY, MAX_REQUEST = 500, 20_000, 65_536


def tokenize(text):
    """Lowercase alphanumeric tokens, length >= 2, stopwords removed."""
    return [t for t in TOKEN_RE.findall(text.lower())
            if len(t) >= 2 and t not in STOPWORDS]


def _validate_document(doc_id, title, body):
    if not isinstance(doc_id, str) or not ID_RE.match(doc_id):
        raise ValueError("id must be 1-128 chars: letters, digits, '.', '_' or '-'")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title is required and must be a non-empty string")
    if len(title) > MAX_TITLE:
        raise ValueError(f"title exceeds {MAX_TITLE} characters")
    if not isinstance(body, str):
        raise ValueError("body is required and must be a string")
    if len(body) > MAX_BODY:
        raise ValueError(f"body exceeds {MAX_BODY} characters")


class SearchIndex:
    """Thread-safe inverted index persisted in SQLite.

    Postings are (term, doc_id, tf); tf counts title hits x3 and body hits x1.
    Upsert/delete rewrite a document's postings in a single transaction.
    """

    def __init__(self, db_path):
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    doc_len INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS postings (
                    term TEXT NOT NULL,
                    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    tf INTEGER NOT NULL,
                    PRIMARY KEY (term, doc_id)
                );
                CREATE INDEX IF NOT EXISTS idx_postings_doc ON postings(doc_id);
            """)
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    def upsert_document(self, doc_id, title, body):
        """Index (or atomically re-index) a document. Returns True if created."""
        _validate_document(doc_id, title, body)
        counts = Counter()
        for term in tokenize(title):
            counts[term] += TITLE_WEIGHT
        counts.update(tokenize(body))
        doc_len = sum(counts.values())
        with self._lock, self._conn:  # one transaction: swap postings atomically
            existed = self._conn.execute(
                "SELECT 1 FROM documents WHERE id = ?", (doc_id,)).fetchone()
            self._conn.execute(
                "INSERT INTO documents(id, title, body, doc_len) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, "
                "body=excluded.body, doc_len=excluded.doc_len",
                (doc_id, title, body, doc_len))
            self._conn.execute("DELETE FROM postings WHERE doc_id = ?", (doc_id,))
            self._conn.executemany(
                "INSERT INTO postings(term, doc_id, tf) VALUES (?, ?, ?)",
                [(term, doc_id, tf) for term, tf in sorted(counts.items())])
        return existed is None

    def get_document(self, doc_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, body, doc_len FROM documents WHERE id = ?",
                (doc_id,)).fetchone()
        return dict(row) if row else None

    def delete_document(self, doc_id):
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            # ON DELETE CASCADE removes its postings in the same transaction.
        return cur.rowcount > 0

    def search(self, query, mode="and", limit=10, offset=0):
        """TF-IDF search. score = sum over matched terms of (1+ln tf) * ln(1+N/df)."""
        if not isinstance(query, str):
            raise ValueError("q is required")
        if mode not in ("and", "or"):
            raise ValueError("mode must be 'and' or 'or'")
        for name, value, lo, hi in (("limit", limit, 1, 100), ("offset", offset, 0, 1_000_000)):
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise ValueError(f"{name} must be an integer between {lo} and {hi}")
        terms = list(dict.fromkeys(tokenize(query)))  # unique, order preserved
        if not terms:
            raise ValueError("query has no searchable terms (empty or stopwords only)")

        with self._lock:
            total_docs = self._conn.execute(
                "SELECT COUNT(*) FROM documents").fetchone()[0]
            if total_docs == 0:
                return {"query": query, "mode": mode, "total": 0, "results": []}
            placeholders = ",".join("?" * len(terms))
            rows = self._conn.execute(
                f"SELECT p.term, p.doc_id, p.tf, d.title FROM postings p "
                f"JOIN documents d ON d.id = p.doc_id WHERE p.term IN ({placeholders})",
                terms).fetchall()
            df = dict(self._conn.execute(
                f"SELECT term, COUNT(*) FROM postings WHERE term IN ({placeholders}) "
                f"GROUP BY term", terms).fetchall())

        if mode == "and" and len(df) < len(terms):
            return {"query": query, "mode": mode, "total": 0, "results": []}
        idf = {t: math.log(1 + total_docs / df[t]) for t in df}
        scores, titles, matched = {}, {}, {}
        for row in rows:
            doc_id = row["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + (1 + math.log(row["tf"])) * idf[row["term"]]
            titles[doc_id] = row["title"]
            matched.setdefault(doc_id, set()).add(row["term"])
        if mode == "and":
            scores = {d: s for d, s in scores.items() if len(matched[d]) == len(terms)}
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))  # doc_id tie-break
        page = ranked[offset:offset + limit]
        return {
            "query": query, "mode": mode, "total": len(ranked),
            "limit": limit, "offset": offset,
            "results": [{"id": d, "title": titles[d], "score": round(s, 6),
                         "matched_terms": sorted(matched[d])} for d, s in page],
        }

    def stats(self):
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS docs, COALESCE(AVG(doc_len), 0) AS avg_len "
                "FROM documents").fetchone()
            terms = self._conn.execute(
                "SELECT COUNT(DISTINCT term) FROM postings").fetchone()[0]
            postings = self._conn.execute("SELECT COUNT(*) FROM postings").fetchone()[0]
        return {"document_count": row["docs"], "term_count": terms,
                "posting_count": postings, "avg_doc_length": round(row["avg_len"], 4)}


def _int_param(params, name, default):
    raw = params.get(name, [None])[0]
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer")


def make_handler(index):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, message):
            self._send(status, {"error": message})

        def _read_json(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise ValueError("invalid Content-Length")
            if length <= 0 or length > MAX_REQUEST:
                raise ValueError("request body missing or too large")
            try:
                payload = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise ValueError("request body must be valid JSON")
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def do_GET(self):
            parsed = urlparse(self.path)
            path, params = parsed.path, parse_qs(parsed.query)
            try:
                if path == "/health":
                    self._send(200, {"status": "ok"})
                elif path == "/stats":
                    self._send(200, index.stats())
                elif path == "/search":
                    q = params.get("q", [None])[0]
                    if q is None:
                        raise ValueError("q query parameter is required")
                    self._send(200, index.search(
                        q, mode=params.get("mode", ["and"])[0],
                        limit=_int_param(params, "limit", 10),
                        offset=_int_param(params, "offset", 0)))
                elif path.startswith("/documents/"):
                    doc = index.get_document(unquote(path[len("/documents/"):]))
                    if doc is None:
                        self._error(404, "document not found")
                    else:
                        self._send(200, doc)
                else:
                    self._error(404, "not found")
            except ValueError as exc:
                self._error(400, str(exc))

        def do_POST(self):
            if urlparse(self.path).path != "/documents":
                return self._error(404, "not found")
            try:
                payload = self._read_json()
                created = index.upsert_document(
                    payload.get("id"), payload.get("title"), payload.get("body"))
            except ValueError as exc:
                return self._error(400, str(exc))
            doc = index.get_document(payload["id"])
            self._send(201 if created else 200, {**doc, "created": created})

        def do_DELETE(self):
            path = urlparse(self.path).path
            if not path.startswith("/documents/"):
                return self._error(404, "not found")
            doc_id = unquote(path[len("/documents/"):])
            if index.delete_document(doc_id):
                self._send(200, {"deleted": doc_id})
            else:
                self._error(404, "document not found")

    return Handler


def main():
    port = int(os.environ.get("PORT", "8019"))
    index = SearchIndex(os.environ.get("DB_PATH", "search_index.db"))
    server = ThreadingHTTPServer(("", port), make_handler(index))
    print(f"search index service on :{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        index.close()


if __name__ == "__main__":
    main()
