"""Download five dated snapshots of MoMA's public collection file.

Source: The Museum of Modern Art (MoMA) collection data,
https://github.com/MuseumofModernArt/collection (file Artworks.csv).

MoMA republishes the file about once a week. Each version is a commit in the
GitHub repository, so an old version can be downloaded by its commit ID. We use
five versions, named by the day MoMA published them. Each file is about 70 MB,
so we keep only the columns we need and save a compressed copy in
data/snapshots/.

Run from the project folder:
    python3 src/get_data.py
"""

from pathlib import Path

import pandas as pd

URL = "https://media.githubusercontent.com/media/MuseumofModernArt/collection/{commit}/Artworks.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "snapshots"

# publication date -> commit ID in MoMA's repository
SNAPSHOTS = {
    "2024-02-20": "224b85433db64905c5ece4eaca2b4c1ac11fe9ed",
    "2024-12-31": "c6ae23cea32853d063e4632b17c5b66f49fbb267",
    "2025-02-11": "5aa0fe7df6cf6744d733d4d176aaa4b013c7eed9",
    "2025-12-30": "e64a37df3107051043c4f0f2a0566792aaa0760b",
    "2026-12-15": "b33c6bc362913b28fd0943d05c65a881bfe3e573",
}

KEEP = [
    "ObjectID", "Title", "Artist", "ConstituentID", "Nationality", "BeginDate", "EndDate",
    "Gender", "Date", "Medium", "CreditLine", "Classification", "Department", "DateAcquired",
    "Cataloged", "OnView", "Depth (cm)", "Height (cm)", "Width (cm)", "Duration (sec.)",
]


def download(date, commit):
    out = OUT / f"moma_{date}.csv.gz"
    if out.exists():
        print(f"{out.name} already saved, skipping")
        return
    full = pd.read_csv(URL.format(commit=commit), low_memory=False)
    slim = full[KEEP].copy()
    slim["HasImage"] = full["ImageURL"].notna().astype(int)   # the link itself is not needed
    slim.to_csv(out, index=False, compression="gzip")
    print(f"Saved {out.name}: {len(slim):,} works, {slim['OnView'].notna().sum():,} on view")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for date, commit in SNAPSHOTS.items():
        download(date, commit)
    print("Done.")
