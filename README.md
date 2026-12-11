# agy-cache-diagnostics

agy の会話 DB（`~/.gemini/antigravity-cli/conversations/*.db`）から、リクエスト間の間隔とキャッシュ読み取りトークン数を取り出して、キャッシュがどれだけ保持されたかを HTML で可視化する。依存は Python 3.10+ の標準ライブラリだけ。

```
python agy_cache.py --open            # report/agy-cache-report.html
python agy_cache.py --csv report/requests.csv
python -m unittest discover -s tests
```
