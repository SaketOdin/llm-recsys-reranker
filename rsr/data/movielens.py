"""MovieLens ``ml-latest-small`` download and loading.

The dataset is fetched from grouplens.org at run time and is never committed: its license
does not allow redistribution. See https://grouplens.org/datasets/movielens/ and the
README.txt shipped inside the archive.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import httpx
import pandas as pd
import structlog

from rsr.domain import Dataset

log = structlog.get_logger(__name__)

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
FOLDER = "ml-latest-small"
_YEAR = re.compile(r"\((\d{4})\)\s*$")
_EXPECTED = ("ratings.csv", "movies.csv")


def download(data_dir: Path, url: str = URL, force: bool = False) -> Path:
    """Download and extract the archive into ``data_dir/ml-latest-small``; returns that folder."""
    target = data_dir / FOLDER
    if not force and all((target / f).exists() for f in _EXPECTED):
        log.info("movielens.cached", path=str(target))
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{FOLDER}.zip"
    log.info("movielens.download", url=url)
    # httpx verifies TLS against certifi's CA bundle (urllib uses the OS store, which is often
    # incomplete on Windows Python installs).
    with httpx.stream("GET", url, timeout=60, follow_redirects=True) as resp, archive.open("wb") as fh:
        resp.raise_for_status()
        for chunk in resp.iter_bytes():
            fh.write(chunk)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            # extract only the expected files, and never outside data_dir
            name = Path(member).name
            if Path(member).parent.name == FOLDER and name.endswith((".csv", ".txt")):
                target.mkdir(parents=True, exist_ok=True)
                (target / name).write_bytes(zf.read(member))
    archive.unlink(missing_ok=True)
    log.info("movielens.ready", path=str(target))
    return target


def is_available(data_dir: Path) -> bool:
    return all((data_dir / FOLDER / f).exists() for f in _EXPECTED)


def load(data_dir: Path) -> Dataset:
    folder = data_dir / FOLDER
    if not is_available(data_dir):
        raise FileNotFoundError(f"{folder} not found - run `rsr download` first")
    ratings = pd.read_csv(folder / "ratings.csv")
    movies = pd.read_csv(folder / "movies.csv")
    years = movies["title"].str.extract(_YEAR)[0].fillna(0).astype(int)
    items = pd.DataFrame({
        "item_id": movies["movieId"].astype("int64"),
        "title": movies["title"].astype(str),
        "genres": movies["genres"].replace("(no genres listed)", "").astype(str),
        "year": years,
    })
    inter = pd.DataFrame({
        "user_id": ratings["userId"].astype("int64"),
        "item_id": ratings["movieId"].astype("int64"),
        "rating": ratings["rating"].astype(float),
        "timestamp": ratings["timestamp"].astype("int64"),
    }).sort_values("timestamp", kind="stable").reset_index(drop=True)
    return Dataset(name="movielens", items=items, interactions=inter)
