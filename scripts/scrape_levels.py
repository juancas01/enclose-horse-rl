"""Download every daily level from enclose.horse (weekly and bonus levels are skipped).

The homepage embeds the full catalogue of daily levels (window.__DAILY_LEVELS__).
Each level's public page, /play/<id>, embeds the level itself (window.__LEVEL__).
We fetch the catalogue once, then each level page, politely rate-limited, and save
one JSON file per level.

The scraper is resumable: levels already on disk are skipped unless --refresh.

Usage:
    python scripts/scrape_levels.py
    python scripts/scrape_levels.py --delay 2 --refresh
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://enclose.horse"
USER_AGENT = "Mozilla/5.0 (enclose-horse-rl academic project; level inventory)"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data"


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def extract_js_value(html, name):
    """Return the JSON value assigned to `window.<name> = ...` in a page."""
    marker = f"window.{name} = "
    start = html.find(marker)
    if start == -1:
        raise ValueError(f"{name} not found in page")
    value, _ = json.JSONDecoder().raw_decode(html, start + len(marker))
    return value


def build_catalogue(home_html):
    """List of (type, catalogue entry) for every daily level, oldest first."""
    daily = extract_js_value(home_html, "__DAILY_LEVELS__")
    return [("daily", e) for e in sorted(daily, key=lambda e: e["dayNumber"])]


def make_record(level_type, entry, page_level):
    """Merge catalogue metadata (type, number, optimal score) with the page's level data."""
    return {
        "id": entry["id"],
        "type": level_type,
        "number": entry["dayNumber"],
        "date": entry["date"],
        "name": page_level.get("name") or entry.get("name"),
        "optimal_score": entry["optimalScore"],
        "budget": page_level["budget"],
        "map": page_level["map"],
        "creator": page_level.get("creatorName"),
        "description": page_level.get("description"),
        "play_count": page_level.get("playCount"),
        "created_at": page_level.get("createdAt"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--refresh", action="store_true", help="re-download existing levels")
    args = parser.parse_args()

    levels_dir = args.out / "levels"
    levels_dir.mkdir(parents=True, exist_ok=True)

    home_html = fetch(BASE_URL + "/")
    catalogue = build_catalogue(home_html)
    (args.out / "catalogue.json").write_text(
        json.dumps([{"type": t, **e} for t, e in catalogue], indent=1), encoding="utf-8"
    )
    print(f"catalogue: {len(catalogue)} daily levels")

    saved, skipped, failed = 0, 0, []
    for i, (level_type, entry) in enumerate(catalogue, 1):
        path = levels_dir / f"{entry['id']}.json"
        if path.exists() and not args.refresh:
            skipped += 1
            continue

        time.sleep(args.delay)
        try:
            page_level = extract_js_value(fetch(f"{BASE_URL}/play/{entry['id']}"), "__LEVEL__")
            if page_level.get("id") != entry["id"]:
                raise ValueError(f"page returned level {page_level.get('id')!r}")
        except Exception as error:  # keep going; failures are reported at the end
            failed.append((entry["id"], str(error)))
            print(f"[{i}/{len(catalogue)}] {entry['id']} FAILED: {error}")
            continue

        record = make_record(level_type, entry, page_level)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        saved += 1
        print(f"[{i}/{len(catalogue)}] {level_type} #{record['number']} {record['id']} "
              f"{record['name']!r}")

    print(f"done: {saved} saved, {skipped} already on disk, {len(failed)} failed")
    for level_id, error in failed:
        print(f"  {level_id}: {error}")


if __name__ == "__main__":
    main()
