"""Public source acquisition. A single archive freezes the input to an entire run."""
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SEASONS = range(2019, 2026)
ROOT = Path(__file__).resolve().parents[1]
LOCAL_RESULTS = ROOT / "local-results"
EVIDENCE = ROOT / "data/injury_evidence.csv"
PRICE_START, PRICE_STOP = "2019-08-01", "2026-06-01"  # stop is exclusive
BERLIN = "Europe/Berlin"


def season_code(year):
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def fixtures_url(year):
    return f"https://www.football-data.co.uk/mmz4281/{season_code(year)}/D1.csv"


def quote_url(symbol):
    params = [int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())
              for s in (PRICE_START, PRICE_STOP)]
    return (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}"
            f"?period1={params[0]}&period2={params[1]}&interval=1d&events=div%2Csplits")


def sources():
    for y in SEASONS:
        yield f"football/{y}.csv", fixtures_url(y)
        yield f"openliga/{y}.json", f"https://api.openligadb.de/getmatchdata/bl1/{y}"
    yield "prices/bvb.json", quote_url("BVB.DE")
    yield "prices/dax.json", quote_url("^GDAXI")
    if not EVIDENCE.is_file():
        return
    with EVIDENCE.open(encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            yield f"club/{i:02d}.json", r["url"]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def download(item):
    name, url = item
    retry = Retry(total=3, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(url, timeout=(10, 45), headers={"User-Agent": "Mozilla/5.0 (historical market research)"})
        response.raise_for_status()
        raw = response.content
    if name.startswith("club/"):
        # Only archive citation metadata. The accompanying facts are hand-coded from the article.
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup.select('script[type="application/ld+json"]'):
            obj = json.loads(tag.get_text())
            if isinstance(obj, dict) and "datePublished" in obj:
                article = {"title": soup.h1.get_text(strip=True), "datePublished": obj["datePublished"]}
                content = json.dumps(article, ensure_ascii=False).encode()
                break
        else:
            raise ValueError(f"Missing BVB article publication date: {url}")
    elif name.endswith(".csv"):
        if not raw.lstrip(b'\xef\xbb\xbf').startswith(b"Div,Date,Time,"):
            raise ValueError(f"Unexpected football CSV: {url}")
        content = raw
    else:
        obj = json.loads(raw)
        if name.startswith("prices/") and not obj["chart"].get("result"):
            raise ValueError(f"Missing Yahoo chart: {url}")
        if name.startswith("openliga/") and not isinstance(obj, list):
            raise ValueError(f"Unexpected OpenLigaDB response: {url}")
        content = raw
    meta = dict(member=name, url=url, retrieved_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                source_sha256=digest(raw), stored_sha256=digest(content))
    return meta, content


def fetch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive, ThreadPoolExecutor(4) as pool:
            rows = []
            for meta, content in pool.map(download, sources()):
                rows.append(meta)
                archive.writestr(meta["member"], content)
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr("manifest.csv", buf.getvalue())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def checked_archive(path):
    with ZipFile(path) as archive:
        manifest = archive.read("manifest.csv")
        rows = list(csv.DictReader(io.StringIO(manifest.decode())))
        supplied = [(r["member"], r["url"]) for r in rows]
        if not EVIDENCE.is_file():
            # Earlier private snapshots can include optional club-article metadata.
            supplied = [(name, url) for name, url in supplied if not re.fullmatch(r"club/\d+\.json", name)]
        if supplied != list(sources()):
            raise ValueError("Archive contents do not match the specified series, seasons and articles")
        data = {r["member"]: archive.read(r["member"]) for r in rows}
        for r in rows:
            if digest(data[r["member"]]) != r["stored_sha256"]:
                raise ValueError(f"Snapshot checksum mismatch: {r['member']}")
    return data, rows
