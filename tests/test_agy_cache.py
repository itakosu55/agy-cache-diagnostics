import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agy_cache  # noqa: E402


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def msg(*fields: tuple[int, int | bytes | str]) -> bytes:
    out = b""
    for f, v in fields:
        if isinstance(v, int):
            out += varint(f << 3) + varint(v)
        else:
            v = v.encode() if isinstance(v, str) else v
            out += varint(f << 3 | 2) + varint(len(v)) + v
    return out


def ts(sec: float) -> bytes:
    return msg((1, int(sec)), (2, int(round(sec % 1 * 1e9))))


def step(start: float, end: float, inp: int, cached: int, traj: str = "t1") -> bytes:
    usage = [(1, 1525), (2, inp), (3, 100)] + ([(5, cached)] if cached else [])
    return msg((1, ts(start)), (7, ts(end)), (9, msg(*usage)), (20, msg((1, traj))))


def make_db(path: Path, steps: list[bytes]) -> None:
    con = sqlite3.connect(path)
    con.execute("create table steps (idx integer primary key, step_type integer, metadata blob)")
    con.execute("create table gen_metadata (idx integer primary key, data blob)")
    con.execute("insert into gen_metadata values (0, ?)", (msg((1, msg((3, 1525), (21, "Gemini 4 Hydrogen (High)")))),))
    con.execute("insert into steps values (0, 14, ?)", (msg((1, ts(999))),))  # 使用量のないステップ
    for i, s in enumerate(steps, start=1):
        con.execute("insert into steps values (?, 15, ?)", (i, s))
    con.commit()
    con.close()


class AgyCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extract_and_classify(self):
        make_db(self.root / "conv-a.db", [
            step(1000, 1010, 20000, 0),        # first
            step(1015, 1020, 3000, 20000),     # 5 秒後にヒット
            step(1020 + 3600, 4630, 23100, 0), # 1 時間後にミス
            step(4700, 4710, 5000, 0),         # 入力が減った → compacted
        ])
        reqs = agy_cache.analyze(agy_cache.collect({"cli": self.root}))
        self.assertEqual([r.status for r in reqs], ["first", "hit", "miss", "compacted"])
        self.assertEqual(reqs[1].gap_s, 5)
        self.assertEqual(reqs[1].prev_prompt_tokens, 20000)
        self.assertAlmostEqual(reqs[1].reuse, 1.0)
        self.assertEqual(reqs[2].gap_s, 3600)
        self.assertEqual(reqs[0].model, "Gemini 4 Hydrogen (High) [1525]")

    def test_subagent_trajectories_are_separate_and_forks_deduplicated(self):
        main = [step(1000, 1010, 20000, 0), step(1015, 1020, 3000, 20000)]
        make_db(self.root / "conv-a.db", main + [step(1012, 1014, 9000, 0, traj="sub")])
        make_db(self.root / "conv-b.db", main)  # フォークされた同じ履歴
        reqs = agy_cache.analyze(agy_cache.collect({"cli": self.root}))
        self.assertEqual(len(reqs), 3)
        self.assertEqual(sorted(r.status for r in reqs), ["first", "first", "hit"])

    def test_html_embeds_data(self):
        make_db(self.root / "conv-a.db", [step(1000, 1010, 20000, 0), step(1015, 1020, 3000, 20000)])
        reqs = agy_cache.analyze(agy_cache.collect({"cli": self.root}))
        out = self.root / "r.html"
        agy_cache.write_html(reqs, out)
        html = out.read_text(encoding="utf-8")
        self.assertNotIn("/*__DATA__*/null", html)
        self.assertIn('"rows":[[1000.0', html)


if __name__ == "__main__":
    unittest.main()
