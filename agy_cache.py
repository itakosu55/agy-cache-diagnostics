"""Antigravity (agy) のキャッシュヒット率を、ローカルの会話 DB から実測で可視化する。

agy は会話ごとに ~/.gemini/antigravity-cli/conversations/<id>.db (SQLite) を残す。
steps.metadata (protobuf) のうち、モデル応答のステップには次の値が入っている。

    metadata.1   作成時刻 (Timestamp)   … リクエスト開始とみなす
    metadata.7   完了時刻 (Timestamp)
    metadata.9   使用量 (ModelUsageStats)
        .1 モデル enum / .2 非キャッシュ入力 / .3 出力 / .4 キャッシュ書き込み
        .5 キャッシュ読み取り / .9 思考トークン / .10 応答トークン
    metadata.20.1 trajectory ID (サブエージェントは別 trajectory)

同じ trajectory の直前のリクエストが終わってから次のリクエストが始まるまでの間隔 (gap) と、
次のリクエストでキャッシュから読めたトークン数を並べると、キャッシュがどれだけ保持されたかがわかる。

使い方:
    python agy_cache.py                 # report/agy-cache-report.html を作る
    python agy_cache.py --csv out.csv   # 1 リクエスト 1 行の CSV も出す
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
import sys
import tempfile
import webbrowser
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "report_template.html"

DEFAULT_ROOTS = {
    "cli": Path.home() / ".gemini" / "antigravity-cli" / "conversations",
    "ide": Path.home() / ".gemini" / "antigravity" / "conversations",
}

# 直前より入力の合計がこれ以上減ったら、会話の圧縮などで先頭が変わったとみなす。
SHRINK_TOLERANCE = 0.98


# --- protobuf (スキーマなしで読む最小限の実装) -------------------------------


def _varint(b: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if i >= len(b):
            raise ValueError("truncated varint")
        x = b[i]
        i += 1
        result |= (x & 0x7F) << shift
        shift += 7
        if x < 0x80:
            return result, i


def pb_fields(b: bytes) -> dict[int, int | bytes]:
    """メッセージの各フィールドの最初の値を返す。"""
    out: dict[int, int | bytes] = {}
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 1:
            v, i = int.from_bytes(b[i : i + 8], "little"), i + 8
        elif wire == 5:
            v, i = int.from_bytes(b[i : i + 4], "little"), i + 4
        elif wire == 2:
            n, i = _varint(b, i)
            v, i = b[i : i + n], i + n
        else:
            raise ValueError(f"unsupported wire type {wire}")
        if i > len(b):
            raise ValueError("truncated field")
        out.setdefault(field, v)
    return out


def pb_timestamp(v: int | bytes | None) -> float | None:
    if not isinstance(v, bytes):
        return None
    f = pb_fields(v)
    sec, nanos = f.get(1, 0), f.get(2, 0)
    return sec + nanos / 1e9 if sec else None


def _str(v: int | bytes | None) -> str | None:
    if isinstance(v, bytes):
        try:
            return v.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return None


# --- 抽出 --------------------------------------------------------------------


@dataclass
class Request:
    source: str
    conversation: str
    trajectory: str
    step: int
    model: str
    start: float
    end: float | None
    input_tokens: int  # キャッシュから読まなかった入力
    cache_read: int
    cache_write: int
    output_tokens: int
    # analyze() が埋める
    prompt_tokens: int = 0
    prev_prompt_tokens: int | None = None
    gap_s: float | None = None
    reuse: float | None = None  # cache_read / 直前の入力合計
    status: str = ""  # first / compacted / hit / miss


def _open_ro(db: Path, tmpdir: Path) -> sqlite3.Connection:
    try:
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        con.execute("select 1 from steps limit 1")
        return con
    except sqlite3.Error:
        # 書き込み中などで開けないときはコピーを読む
        copy = tmpdir / db.name
        for suffix in ("", "-wal", "-shm"):
            src = db.with_name(db.name + suffix)
            if src.exists():
                shutil.copy2(src, copy.with_name(copy.name + suffix))
        return sqlite3.connect(f"file:{copy.as_posix()}?mode=ro", uri=True)


def _model_names(con: sqlite3.Connection) -> dict[int, str]:
    """gen_metadata から モデル enum → 表示名 を拾う。"""
    names: dict[int, str] = {}
    try:
        rows = con.execute("select data from gen_metadata").fetchall()
    except sqlite3.Error:
        return names
    for (data,) in rows:
        try:
            gen = pb_fields(data).get(1)
            if not isinstance(gen, bytes):
                continue
            g = pb_fields(gen)
            enum, name = g.get(3), _str(g.get(21)) or _str(g.get(19))
            if isinstance(enum, int) and name:
                names.setdefault(enum, name)
        except ValueError:
            continue
    return names


def read_db(db: Path, source: str, tmpdir: Path, model_names: dict[int, str]) -> list[Request]:
    con = _open_ro(db, tmpdir)
    try:
        model_names.update({k: v for k, v in _model_names(con).items() if k not in model_names})
        rows = con.execute("select idx, metadata from steps where metadata is not null order by idx").fetchall()
    finally:
        con.close()
    out = []
    for idx, meta in rows:
        try:
            m = pb_fields(meta)
            usage = m.get(9)
            if not isinstance(usage, bytes):
                continue
            u = pb_fields(usage)
            start = pb_timestamp(m.get(1))
            if start is None:
                continue
            traj = m.get(20)
            traj_id = _str(pb_fields(traj).get(1)) if isinstance(traj, bytes) else None
            enum = u.get(1, 0)
            out.append(
                Request(
                    source=source,
                    conversation=db.stem,
                    trajectory=traj_id or db.stem,
                    step=idx,
                    model=str(enum),
                    start=start,
                    end=pb_timestamp(m.get(7)) or pb_timestamp(m.get(8)),
                    input_tokens=int(u.get(2, 0)),
                    cache_read=int(u.get(5, 0)),
                    cache_write=int(u.get(4, 0)),
                    output_tokens=int(u.get(3, 0)),
                )
            )
        except ValueError:
            continue
    return out


def collect(roots: dict[str, Path]) -> list[Request]:
    requests: list[Request] = []
    model_names: dict[int, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for source, root in roots.items():
            if not root.is_dir():
                continue
            for db in sorted(root.glob("*.db")):
                try:
                    requests += read_db(db, source, Path(tmp), model_names)
                except sqlite3.Error as e:
                    print(f"skip {db.name}: {e}", file=sys.stderr)
    for r in requests:
        name = model_names.get(int(r.model))
        r.model = f"{name} [{r.model}]" if name else f"model {r.model}"
    return requests


# --- 分析 --------------------------------------------------------------------


def analyze(requests: list[Request]) -> list[Request]:
    """同じ trajectory の直前のリクエストと比べて、間隔とキャッシュの再利用率を出す。"""
    chains: dict[tuple[str, str, str], list[Request]] = {}
    for r in requests:
        r.prompt_tokens = r.input_tokens + r.cache_read + r.cache_write
        chains.setdefault((r.source, r.conversation, r.trajectory), []).append(r)
    for chain in chains.values():
        chain.sort(key=lambda r: (r.start, r.step))
        prev = None
        for r in chain:
            if prev is None:
                r.status = "first"
            else:
                r.prev_prompt_tokens = prev.prompt_tokens
                r.gap_s = max(0.0, r.start - (prev.end or prev.start))
                if prev.prompt_tokens:
                    r.reuse = min(1.0, r.cache_read / prev.prompt_tokens)
                if r.prompt_tokens < prev.prompt_tokens * SHRINK_TOLERANCE:
                    r.status = "compacted"
                else:
                    r.status = "hit" if r.cache_read > 0 else "miss"
            prev = r
    # 会話のフォークなどで同じリクエストが複数の DB に残るので 1 件にまとめる
    unique: dict[tuple, Request] = {}
    for r in requests:
        unique.setdefault((round(r.start, 3), r.input_tokens, r.cache_read, r.output_tokens), r)
    return sorted(unique.values(), key=lambda r: r.start)


# --- 出力 --------------------------------------------------------------------

COLUMNS = [
    "source", "conversation", "trajectory", "step", "model", "start", "end",
    "input_tokens", "cache_read", "cache_write", "output_tokens",
    "prompt_tokens", "prev_prompt_tokens", "gap_s", "reuse", "status",
]


def write_csv(requests: list[Request], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in requests:
            w.writerow(asdict(r))


def write_html(requests: list[Request], path: Path) -> None:
    models = sorted({r.model for r in requests})
    convs = sorted({r.conversation for r in requests})
    statuses = ["first", "compacted", "hit", "miss"]
    # 埋め込みを小さくするため配列で持つ
    rows = [
        [
            round(r.start, 3),
            round(r.gap_s, 3) if r.gap_s is not None else None,
            r.input_tokens,
            r.cache_read,
            r.prev_prompt_tokens,
            models.index(r.model),
            statuses.index(r.status),
            convs.index(r.conversation),
            r.source,
            r.output_tokens,
        ]
        for r in requests
    ]
    data = {"models": models, "statuses": statuses, "conversations": convs, "rows": rows}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="agy のキャッシュヒット率を会話 DB から可視化する")
    p.add_argument("--root", action="append", metavar="[NAME=]DIR",
                   help="会話 DB のディレクトリ (複数可)。省略時は agy CLI と IDE の既定の場所")
    p.add_argument("--out", type=Path, default=HERE / "report" / "agy-cache-report.html")
    p.add_argument("--csv", type=Path, help="1 リクエスト 1 行の CSV の出力先")
    p.add_argument("--open", action="store_true", help="作ったレポートをブラウザで開く")
    args = p.parse_args(argv)

    if args.root:
        roots = {}
        for spec in args.root:
            name, _, d = spec.rpartition("=") if "=" in spec else ("", "", spec)
            roots[name or Path(d).parent.name] = Path(d).expanduser()
    else:
        roots = DEFAULT_ROOTS

    requests = analyze(collect(roots))
    if not requests:
        print("使用量の記録が見つかりませんでした: " + ", ".join(map(str, roots.values())), file=sys.stderr)
        return 1

    write_html(requests, args.out)
    if args.csv:
        write_csv(requests, args.csv)

    counts = {s: sum(r.status == s for r in requests) for s in ("first", "hit", "miss", "compacted")}
    total_in = sum(r.prompt_tokens for r in requests)
    total_cached = sum(r.cache_read for r in requests)
    print(f"{len(requests)} リクエスト（重複を除く） / {len({r.conversation for r in requests})} 会話")
    print("  " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"  入力トークンのうちキャッシュから読んだ割合: {total_cached / total_in:.1%}" if total_in else "")
    print(f"レポート: {args.out}")
    if args.csv:
        print(f"CSV: {args.csv}")
    if args.open:
        webbrowser.open(args.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
