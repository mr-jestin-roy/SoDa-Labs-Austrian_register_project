"""Offline tests (no GPU, no servers):  python -m unittest discover -s tests  (from pipeline/)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
REPO = PIPE.parent.parent
sys.path.insert(0, str(PIPE))

import config as C  # noqa: E402
from decider_client import from_response, to_payload  # noqa: E402
from detectors import detect  # noqa: E402
from html_parser import parse_html  # noqa: E402
from postprocess import assemble, build_items, date_violations, prepare_half  # noqa: E402

SMOKE = REPO / "Phase 2 Parish Pernegg" / "smoke_jev_qwen_vs_chandra"
PHASE1 = REPO / "Phase 1-Full Scale Digitisation Nov-Dec jupyter files"
CHANDRA_SPREAD = SMOKE / "out_chandra" / "Seite_11-12" / "Seite_11-12.html"
HALLUCINATED = PHASE1 / "chandra_html_output_8758" / "Hallucinated_Seite_81-82_R.html"
QWEN_LOOP = SMOKE / "out_qwen" / "Seite_63-64_L" / "Seite_63-64_L.html"


def _lex():
    try:
        from rtb import RTBLexicon
        return RTBLexicon(C.lexicon_dir())
    except FileNotFoundError:
        return None


LEX = _lex()
HAVE_FIXTURES = CHANDRA_SPREAD.exists() and HALLUCINATED.exists() and QWEN_LOOP.exists()
needs_fixtures = unittest.skipUnless(HAVE_FIXTURES, "repo Chandra HTML fixtures not present (e.g. on the VM)")


@needs_fixtures
class ParserTests(unittest.TestCase):
    def test_chandra_layout_html(self):
        p = parse_html(CHANDRA_SPREAD.read_text(encoding="utf-8"))
        self.assertTrue(p.has_table)
        self.assertEqual(p.header[1], "Im Jahre 1895 / gestorben")
        self.assertIn("Namen des Gestorbenen", p.header)
        self.assertGreaterEqual(len(p.rows), 7)
        self.assertEqual(p.rows[0][3], "Rassgraben")
        self.assertTrue(any(b["label"] == "Section-Header" for b in p.text_blocks))

    def test_all_phase1_html_parse(self):
        files = sorted((PHASE1 / "chandra_html_output_8758").glob("*.html")) + \
            sorted((PHASE1 / "chandra_output").rglob("*.html"))
        self.assertTrue(files)
        for f in files:
            p = parse_html(f.read_text(encoding="utf-8"))
            if p.has_table:
                self.assertTrue(all(len(r) == len(p.header) for r in p.rows), f.name)

    def test_truncated_html(self):
        h = CHANDRA_SPREAD.read_text(encoding="utf-8")[:3000]
        p = parse_html(h)
        self.assertTrue(p.has_table)
        self.assertGreaterEqual(len(p.rows), 1)

    def test_text_only(self):
        p = parse_html('<div data-label="Text"><p>Hello</p></div>')
        self.assertFalse(p.has_table)
        self.assertEqual(p.text_blocks[0]["text"], "Hello")


@needs_fixtures
class DetectorTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(detect(CHANDRA_SPREAD.read_text(encoding="utf-8"), "stop")[0], [])

    def test_truncated(self):
        self.assertIn("truncated", detect("<table><tr><td>x</td></tr>", "length")[0])

    def test_text_blocks(self):
        self.assertIn("text_blocks", detect('<div data-label="Text"><p>a b c</p></div>', "stop")[0])

    def test_token_loops(self):
        self.assertIn("token_loop", detect(HALLUCINATED.read_text(encoding="utf-8"), "stop")[0])
        self.assertIn("token_loop", detect(QWEN_LOOP.read_text(encoding="utf-8"), "length")[0])

    def test_empty_cell_loop(self):
        h = "<table>" + "<tr>" + "<td></td>" * 13 + "</tr>" * 1 + ("<tr>" + "<td></td>" * 13 + "</tr>") * 20 + "</table>"
        self.assertIn("empty_cell_loop", detect(h, "stop")[0])
        few = "<table><tr><td>1</td><td>Posch</td></tr>" + ("<tr>" + "<td></td>" * 13 + "</tr>") * 5 + "</table>"
        self.assertNotIn("empty_cell_loop", detect(few, "stop")[0])

    def test_repeated_rows(self):
        h = "<table>" + "<tr><td>3</td><td>Posch Maria</td></tr>" * 4 + "</table>"
        self.assertIn("repeated_rows", detect(h, "stop")[0])


@unittest.skipIf(LEX is None or not HAVE_FIXTURES, "lexicon or fixtures not available")
class RTBTests(unittest.TestCase):
    def names(self, r, kind="surname"):
        return [c.name for c in LEX.candidates(r, kind=kind)]

    def test_poster5_pairs(self):
        self.assertIn("Staude", self.names("Staudt"))
        self.assertEqual(self.names("Süpe")[0], "Süpke")
        self.assertIn("Volkmer", self.names("Wolkmer")[:2])
        self.assertEqual(self.names("Sarkasse", kind="occupation")[0], "Sparkasse")

    def test_extract(self):
        self.assertEqual(LEX.extract_surname("Elisabeth\nSommer\nDünstmage"), "Sommer")
        self.assertEqual(LEX.extract_surname("Frank, Maria"), "Frank")
        self.assertEqual(LEX.extract_surname("Victoria\ngeb.\nEisenberger"), "Eisenberger")
        self.assertEqual(LEX.extract_surname("Frank Gregor geb. in Puntaus"), "Frank")
        self.assertEqual(LEX.extract_surname("Posch Johann", surname_first=True), "Posch")

    def test_items_and_assemble(self):
        book = C.BOOK_FALLBACK["8758"]
        prep = prepare_half(CHANDRA_SPREAD.read_text(encoding="utf-8"), book, LEX)
        self.assertEqual([prep["header"][i] for i in prep["surname_cols"]], ["Namen des Gestorbenen"])
        items = build_items(prep, book)
        rtb = [it for it in items if it["kind"] == "rtb"]
        self.assertTrue(rtb)
        for it in rtb:   # OCR reading always first, "none of these" always last, unique
            self.assertEqual(it["options"][-1], "none of these")
            self.assertEqual(len(set(it["options"])), len(it["options"]))
        res = [{"probs": [0.9] + [0.1 / (len(i["options"]) - 1)] * (len(i["options"]) - 1), "choice": 0,
                "abstain": False} for i in items]
        dec = assemble(prep, items, res)
        self.assertEqual(dec["page_type"]["choice"], "baptism")
        self.assertTrue(all(not x["changed"] for r in dec["rows"] for x in r["rtb"]))


@needs_fixtures
class MiscTests(unittest.TestCase):
    def test_dates(self):
        book = C.BOOK_FALLBACK["12276"]
        self.assertEqual(date_violations("geb. 12. 3. 1908", book), [])
        self.assertEqual(date_violations("am 9. 3. 2007", book)[0]["kind"], "implausible")
        self.assertEqual(date_violations("+ 1986", book)[0]["kind"], "after_book_end")

    def test_decider_adapter(self):
        items = [{"question": "q", "options": ["a", "b"], "context": "c", "kind": "x"}]
        self.assertEqual(to_payload(items), {"items": [{"question": "q", "options": ["a", "b"], "context": "c"}]})
        r = from_response({"results": [{"probs": [0.2, 0.8], "choice": 1, "abstain": False}]}, items)
        self.assertEqual(r[0]["choice"], 1)

    def test_xlsx(self):
        from xlsx_writer import write_half
        book = C.BOOK_FALLBACK["8758"]
        prep = prepare_half(CHANDRA_SPREAD.read_text(encoding="utf-8"), book, LEX)
        items = build_items(prep, book)
        dec = assemble(prep, items, [None] * len(items))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.xlsx"
            write_half(p, {"book": book.title, "label": "Seite 11-12", "side": "L", "issues": []}, prep, dec)
            import openpyxl
            ws = openpyxl.load_workbook(p)["Table"]
            self.assertTrue(str(ws["A1"].value).startswith("book: 8758"))
            self.assertEqual(ws.cell(row=2, column=len(prep["header"]) + 1).value, "p_filler")


if __name__ == "__main__":
    unittest.main()


class PayloadTests(unittest.TestCase):
    def test_penalties(self):
        from chandra_client import build_payload, join_prefix
        b = build_payload("chandra", "P", "data:x", retry=False, prefix=False)
        self.assertNotIn("repetition_penalty", b)
        self.assertEqual(b["max_tokens"], 4096)
        b = build_payload("chandra", "P", "data:x", retry=False, prefix=False, max_tokens=3000, first_penalty=1.05)
        self.assertEqual((b["repetition_penalty"], b["max_tokens"]), (1.05, 3000))
        b = build_payload("chandra", "P", "data:x", retry=True, prefix=True, retry_penalty=1.08)
        self.assertEqual(b["repetition_penalty"], 1.08)
        self.assertTrue(b["continue_final_message"])
        self.assertEqual(b["messages"][-1], {"role": "assistant", "content": "<table"})
        self.assertEqual(join_prefix('border="1">'), '<table border="1">')

    def test_client_pool_limits(self):
        import asyncio
        from chandra_client import ChandraClient

        async def mk():
            c = ChandraClient("http://127.0.0.1:1/v1", "chandra", "P", concurrency=32)
            limits = c.client._transport._pool._max_connections
            await c.aclose()
            return limits
        self.assertGreaterEqual(asyncio.run(mk()), 32)


class ParishModeTests(unittest.TestCase):
    def test_catalog(self):
        try:
            csvp = C.books_csv()
        except FileNotFoundError:
            self.skipTest("books_1900_1938.csv not available")
        b = C.load_parish_books(csvp, "bruck-an-der-mur")
        self.assertEqual(sum(not x.is_index for x in b.values()), 22)
        first = next(iter(b.values()))
        self.assertFalse(first.is_index)               # non-index books come first
        self.assertEqual(first.parish, "Bruck an der Mur")
        self.assertTrue(first.title.startswith(first.sig + " "))
        p = C.load_parish_books(csvp, "pernegg")["8758"]
        self.assertEqual((p.expected_type, p.start, p.end), ("death", 1894, 1938))

    def test_paths(self):
        p = C.Paths.for_parish("frohnleiten")
        self.assertEqual(str(p.db), str(C.MATRICULA_ROOT / "graz-seckau/frohnleiten/work/state.sqlite"))
        self.assertEqual(str(p.raw_book("12119")), str(C.MATRICULA_ROOT / "graz-seckau/raw/frohnleiten/12119"))
        self.assertEqual(C.Paths(Path("/mnt/pernegg")).raw_book("8758").name, "oesterreich_graz-seckau_Pernegg_8758")

    def test_town_match(self):
        from rtb import parish_key, town_matches
        self.assertEqual(parish_key("Bruck an der Mur"), "bruck")
        self.assertEqual(parish_key("Roethelstein"), "rothelstein")
        self.assertTrue(town_matches("Bruck (Mur)[Steiermark]", "steiermark bruck (mur)[steiermark]", "Bruck an der Mur"))
        self.assertFalse(town_matches("Bruck (Leitha)[Niederdonau]", "niederdonau", "Bruck an der Mur"))
        self.assertTrue(town_matches("Pernegg (Steiermark)", "pernegg (steiermark)", "Pernegg"))

    def test_split_book(self):
        from PIL import Image
        from split_book import needs_split, split_book
        with tempfile.TemporaryDirectory() as d:
            raw, out = Path(d) / "raw", Path(d) / "halves"
            raw.mkdir()
            Image.new("RGB", (200, 100), "white").save(raw / "Seite 1-2.jpg")
            Image.new("RGB", (100, 200), "white").save(raw / "Deckel.jpg")
            self.assertTrue(needs_split(raw, out))
            r = split_book(raw, out, workers=1)
            self.assertEqual((r["spreads"], r["single"]), (1, 1))
            self.assertEqual(sorted(p.name for p in out.glob("*.jpg")), ["Deckel_F.jpg", "Seite 1-2_L.jpg", "Seite 1-2_R.jpg"])
            self.assertEqual(Image.open(out / "Seite 1-2_L.jpg").size, (100, 100))
            self.assertFalse(needs_split(raw, out))
