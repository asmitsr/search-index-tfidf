import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from app import SearchIndex, make_handler, tokenize


class SearchIndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.index = SearchIndex(os.path.join(self.tmp.name, "test.db"))

    def tearDown(self):
        self.index.close()
        self.tmp.cleanup()

    def seed(self):
        self.index.upsert_document("d1", "Python search", "python python indexing basics")
        self.index.upsert_document("d2", "Cooking rice", "rice water salt cooking")
        self.index.upsert_document("d3", "Search engines", "indexing ranking search")

    def test_tokenize_lowercase_stopwords_and_min_length(self):
        self.assertEqual(tokenize("The Quick, brown FOX! a I go"),
                         ["quick", "brown", "fox", "go"])

    def test_index_and_get_document(self):
        self.assertTrue(self.index.upsert_document("d1", "Hello World", "hello body"))
        doc = self.index.get_document("d1")
        self.assertEqual(doc["title"], "Hello World")
        # title: hello x3 + world x3, body: hello + body -> doc_len 8
        self.assertEqual(doc["doc_len"], 8)
        self.assertIsNone(self.index.get_document("missing"))

    def test_search_ranks_higher_tf_first(self):
        self.seed()
        results = self.index.search("python")["results"]
        self.assertEqual([r["id"] for r in results], ["d1"])

    def test_title_weight_beats_body_only_match(self):
        self.index.upsert_document("body-doc", "Plain notes", "zebra")
        self.index.upsert_document("title-doc", "Zebra notes", "plain")
        results = self.index.search("zebra")["results"]
        self.assertEqual(results[0]["id"], "title-doc")

    def test_and_mode_requires_all_terms(self):
        self.seed()
        results = self.index.search("search indexing", mode="and")["results"]
        self.assertEqual({r["id"] for r in results}, {"d1", "d3"})
        self.assertEqual(self.index.search("search rice", mode="and")["total"], 0)

    def test_or_mode_matches_any_term(self):
        self.seed()
        result = self.index.search("python rice", mode="or")
        self.assertEqual({r["id"] for r in result["results"]}, {"d1", "d2"})

    def test_rare_term_outranks_common_term_document(self):
        # idf: a doc matching only the rare term beats one matching only a common term.
        for i in range(5):
            self.index.upsert_document(f"common-{i}", "Notes", "common shared text")
        self.index.upsert_document("rare-doc", "Notes", "rare shared text")
        results = self.index.search("common rare", mode="or")["results"]
        self.assertEqual(results[0]["id"], "rare-doc")

    def test_upsert_reindexes_without_duplicate_postings(self):
        self.index.upsert_document("d1", "Alpha", "alpha beta")
        before = self.index.stats()
        self.assertFalse(self.index.upsert_document("d1", "Gamma", "gamma delta"))
        self.assertEqual(self.index.search("alpha")["total"], 0)
        self.assertEqual(self.index.search("gamma")["total"], 1)
        after = self.index.stats()
        self.assertEqual(after["document_count"], 1)
        self.assertEqual(after["posting_count"], before["posting_count"])

    def test_delete_removes_document_and_postings(self):
        self.seed()
        self.assertTrue(self.index.delete_document("d1"))
        self.assertFalse(self.index.delete_document("d1"))
        self.assertEqual(self.index.search("python")["total"], 0)
        self.assertEqual(self.index.stats()["document_count"], 2)

    def test_pagination_and_total(self):
        for i in range(5):
            self.index.upsert_document(f"d{i}", "Shared topic", "shared content")
        page1 = self.index.search("shared", limit=2, offset=0)
        page2 = self.index.search("shared", limit=2, offset=2)
        self.assertEqual(page1["total"], 5)
        self.assertEqual(len(page1["results"]), 2)
        self.assertTrue({r["id"] for r in page1["results"]}
                        .isdisjoint(r["id"] for r in page2["results"]))
        self.assertEqual(self.index.search("shared", limit=2, offset=99)["results"], [])

    def test_deterministic_tie_break_by_doc_id(self):
        self.index.upsert_document("b-doc", "Same title", "same body")
        self.index.upsert_document("a-doc", "Same title", "same body")
        results = self.index.search("same")["results"]
        self.assertEqual([r["id"] for r in results], ["a-doc", "b-doc"])
        self.assertEqual(results[0]["score"], results[1]["score"])

    def test_stats(self):
        self.seed()
        stats = self.index.stats()
        self.assertEqual(stats["document_count"], 3)
        self.assertGreater(stats["term_count"], 0)
        self.assertGreater(stats["avg_doc_length"], 0)

    def test_validation_errors(self):
        for args in [(None, "T", "B"), ("bad id!", "T", "B"), ("d1", "", "B"),
                     ("d1", "T", None), ("d1", "x" * 501, "B"), ("d1", "T", "x" * 20001)]:
            with self.assertRaises(ValueError):
                self.index.upsert_document(*args)

    def test_search_validation(self):
        self.seed()
        for kwargs in [{"query": ""}, {"query": "the and of"},
                       {"query": "python", "mode": "xor"},
                       {"query": "python", "limit": 0},
                       {"query": "python", "limit": 101},
                       {"query": "python", "offset": -1}]:
            with self.assertRaises(ValueError):
                self.index.search(**kwargs)

    def test_concurrent_upserts_stay_consistent(self):
        def worker(n):
            for i in range(10):
                self.index.upsert_document(f"doc-{n}-{i}", "Thread topic", "thread body")
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(self.index.stats()["document_count"], 40)
        self.assertEqual(self.index.search("thread", limit=100)["total"], 40)


class HttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.index = SearchIndex(os.path.join(self.tmp.name, "http.db"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.index))
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.index.close()
        self.tmp.cleanup()

    def request(self, method, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_http_round_trip_and_errors(self):
        status, body = self.request("GET", "/health")
        self.assertEqual((status, body), (200, {"status": "ok"}))

        status, body = self.request("POST", "/documents",
                                    {"id": "d1", "title": "Python", "body": "python search"})
        self.assertEqual(status, 201)
        self.assertTrue(body["created"])

        status, body = self.request("POST", "/documents",
                                    {"id": "d1", "title": "Python", "body": "python search"})
        self.assertEqual(status, 200)
        self.assertFalse(body["created"])

        status, body = self.request("GET", "/search?q=python")
        self.assertEqual(status, 200)
        self.assertEqual(body["results"][0]["id"], "d1")

        status, body = self.request("GET", "/stats")
        self.assertEqual(body["document_count"], 1)

        self.assertEqual(self.request("POST", "/documents", {"id": "d2"})[0], 400)
        self.assertEqual(self.request("GET", "/search")[0], 400)
        self.assertEqual(self.request("GET", "/search?q=the")[0], 400)
        self.assertEqual(self.request("GET", "/search?q=python&limit=abc")[0], 400)
        self.assertEqual(self.request("GET", "/documents/nope")[0], 404)
        self.assertEqual(self.request("DELETE", "/documents/nope")[0], 404)
        self.assertEqual(self.request("DELETE", "/documents/d1")[0], 200)


if __name__ == "__main__":
    unittest.main()
