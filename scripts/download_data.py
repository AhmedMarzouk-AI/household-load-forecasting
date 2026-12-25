"""Download the UCI household power dataset into data/."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://archive.ics.uci.edu/static/public/235/"
       "individual+household+electric+power+consumption.zip")


def main() -> None:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    target = data / "household_power_consumption.txt"
    if target.exists():
        print(f"already present: {target}")
        return
    archive = data / "power.zip"
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data)
    archive.unlink()
    print(f"wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
