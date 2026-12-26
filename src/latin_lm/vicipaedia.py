"""Ingest Vicipaedia (Latin Wikipedia) from the Wikimedia Cirrus search dumps.

Why Vicipaedia: the scraped corpus is literary Latin with almost no
entity-dense factual prose, and the chat experiments showed facts failing to
bind. Vicipaedia is ~140k articles of exactly the missing register — modern
expository Latin stating facts about named entities.

Why the Cirrus dumps: they carry *pre-extracted plain text* per article
(the ``text`` field), so no wikitext parsing is needed. Current layout:

    <index_url>/<YYYYMMDD>/index_name=lawiki_content/lawiki_content-*.json.bz2

Each shard is NDJSON alternating ``{"index": {...}}`` action lines with
document lines (``page_id``, ``title``, ``namespace``, ``text``,
``category`` — including Vicipaedia's own "Latinitas" quality grades, used
here to drop pages the community marked as bad Latin).

Output: one JSONL record per kept article, same schema as the Latin Library
scrape (work_id/author/title/register/text/n_chars/n_words), register
"vicipaedia", normalized by the shared ``[normalize]`` config. ``prepare``
picks the file up via ``[scrape] extra_corpus_paths``.

    uv run vicipaedia                       # resolve latest dump, download, extract
    uv run vicipaedia --config configs/vicipaedia.toml
"""

from __future__ import annotations

import argparse
import bz2
import json
import re
import sys
from pathlib import Path

import requests

from .config import Config, VicipaediaConfig, load_config
from .normalize import normalize_text

_HREF_RE = re.compile(r'href="([^"]+)"')
_LATINITAS_BAD_RE = re.compile(r"^Latinitas -\d")


# --------------------------------------------------------------------------- #
# dump resolution and download
# --------------------------------------------------------------------------- #

def _links(html: str) -> list[str]:
    return _HREF_RE.findall(html)


def resolve_dump_urls(cfg: VicipaediaConfig, session: requests.Session) -> list[str]:
    """Find the newest dated directory under index_url that has lawiki_content
    shards, and return the shard URLs."""
    if cfg.dump_url:
        return [cfg.dump_url]
    base = cfg.index_url.rstrip("/") + "/"
    index = session.get(base, timeout=60)
    index.raise_for_status()
    dates = sorted(l.strip("/") for l in _links(index.text) if re.fullmatch(r"\d{8}/", l))
    if not dates:
        raise SystemExit(f"no dated dump directories found at {base}")
    for date in reversed(dates):
        content_dir = f"{base}{date}/index_name%3Dlawiki_content/"
        listing = session.get(content_dir, timeout=60)
        if listing.status_code != 200:
            continue
        shards = [l for l in _links(listing.text) if l.endswith(".json.bz2")]
        if shards:
            return [content_dir + shard for shard in sorted(shards)]
    raise SystemExit("no lawiki_content shard found in any dated directory")


def download(url: str, cache_dir: Path, session: requests.Session) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / url.rsplit("/", 1)[-1]
    if dest.exists() and dest.stat().st_size > 0:
        print(f"cached: {dest}")
        return dest
    print(f"downloading {url} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\r  {done / 1e6:,.0f} MB", end="", flush=True)
    print()
    tmp.replace(dest)
    return dest


# --------------------------------------------------------------------------- #
# parsing and filtering
# --------------------------------------------------------------------------- #

def iter_docs(lines) -> "Iterator[dict]":
    """Yield document dicts from Cirrus NDJSON, skipping action lines."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "page_id" in obj and "text" in obj:
            yield obj  # anything else is an action line ({"index": ...}) or junk


def keep_doc(doc: dict, cfg: VicipaediaConfig) -> bool:
    if doc.get("namespace", 0) != 0:
        return False
    title = doc.get("title") or ""
    text = doc.get("text") or ""
    if not title or len(text) < cfg.min_text_chars:
        return False
    if any(pat in title for pat in cfg.exclude_title_patterns):
        return False
    if cfg.exclude_latinitas_negative:
        for cat in doc.get("category", []):
            if _LATINITAS_BAD_RE.match(cat):
                return False
    return True


def to_record(doc: dict, cfg: Config) -> dict:
    """One corpus record, same schema as the Latin Library scrape. The title
    is prepended as a heading line: Cirrus text does not repeat it, and the
    entity name belongs with its article."""
    title = doc["title"].strip()
    text = normalize_text(f"{title}\n\n{doc['text']}", cfg.normalize)
    return {
        "work_id": f"vicipaedia/{doc['page_id']}",
        "author": "Vicipaedia",
        "title": title,
        "register": "vicipaedia",
        "source_url": f"https://la.wikipedia.org/wiki/{title.replace(' ', '_')}",
        "text": text,
        "n_chars": len(text),
        "n_words": len(text.split()),
    }


def extract(shard_paths: list[Path], cfg: Config) -> tuple[list[dict], dict]:
    vp = cfg.vicipaedia
    records: list[dict] = []
    stats = {"docs": 0, "kept": 0}
    for path in shard_paths:
        with bz2.open(path, "rt", encoding="utf-8") as f:
            for doc in iter_docs(f):
                stats["docs"] += 1
                if not keep_doc(doc, vp):
                    continue
                records.append(to_record(doc, cfg))
                stats["kept"] += 1
                if vp.max_articles and stats["kept"] >= vp.max_articles:
                    return records, stats
    return records, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract Vicipaedia into a corpus JSONL")
    ap.add_argument("--config", default="configs/default.toml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    vp = cfg.vicipaedia

    session = requests.Session()
    session.headers["User-Agent"] = vp.user_agent
    urls = resolve_dump_urls(vp, session)
    shards = [download(url, Path(vp.cache_dir), session) for url in urls]

    records, stats = extract(shards, cfg)
    ids = [r["work_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate page ids in extraction; refusing to write")

    out = Path(vp.out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    chars = sum(r["n_chars"] for r in records)
    print(f"kept {stats['kept']:,} of {stats['docs']:,} articles "
          f"({chars / 1e6:,.1f}M chars) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
