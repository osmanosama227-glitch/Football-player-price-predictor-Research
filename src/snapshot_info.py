"""Print and save the facts about the raw Transfermarkt snapshot that the paper quotes (Section III) plus SHA-256 hashes,
so the exact snapshot can be identified later (the download script always fetches the newest data).

Usage:  python src/snapshot_info.py      -> prints a check table and writes results/data_snapshot.json
Put the hashes in the README / the Zenodo record. If a number differs from the paper, fix the paper, not the data.
"""
import hashlib, json
import pandas as pd
from config import RAW, ROOT

PAPER = {"players": 50149, "valuations": 656301, "appearances": 1894350,
         "valuations_to": "2026-06-12", "appearances_from": "2012-07", "appearances_to": "2026-06"}


def _path(name):
    for ext in (".csv.gz", ".csv"):
        if (RAW / f"{name}{ext}").exists():
            return RAW / f"{name}{ext}"
    raise FileNotFoundError(f"{name} not found in {RAW}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out, rows = {}, []
    pl = pd.read_csv(_path("players"), usecols=["player_id"])
    va = pd.read_csv(_path("player_valuations"), usecols=["player_id", "date"], parse_dates=["date"])
    ap = pd.read_csv(_path("appearances"), usecols=["player_id", "date"], parse_dates=["date"])
    found = {"players": len(pl), "valuations": len(va), "appearances": len(ap),
             "valuations_to": str(va.date.max().date()), "appearances_from": ap.date.min().strftime("%Y-%m"),
             "appearances_to": ap.date.max().strftime("%Y-%m")}
    for k, v in found.items():
        rows.append((k, PAPER[k], v, "OK" if PAPER[k] == v else "DIFFERS"))
    print(f"{'item':20s}{'paper':>14s}{'data':>14s}  check")
    for k, p, v, c in rows:
        print(f"{k:20s}{str(p):>14s}{str(v):>14s}  {c}")
    out["counts"] = found
    out["sha256"] = {n: sha256(_path(n)) for n in ("players", "player_valuations", "appearances")}
    for n, h in out["sha256"].items():
        print(f"sha256 {n}: {h}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_snapshot.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
