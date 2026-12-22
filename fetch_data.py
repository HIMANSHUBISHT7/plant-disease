"""Downloads the photos used to train and test the model into data/ (git-ignored).

    python fetch_data.py             # PlantVillage subset: training and the lab-photo test (2.2 GB download, ~250 MB kept)
    python fetch_data.py --plantdoc  # PlantDoc field photos: the field-photo test (1 GB download, ~100 MB kept)

PlantVillage (Hughes & Salathe 2015, CC BY-SA 3.0) comes from the Hugging Face copy `mohanty/PlantVillage`, which
ships the official split that keeps photos of the same leaf on the same side, and a map from photo to leaf.
All photos of the three classes the model knows are kept; of every other class a fixed sample is kept, to
train and test "not sure". PlantDoc (Singh et al. 2020, CC BY 4.0) holds photos taken in the field and is
used only for testing. Both downloads can be resumed.
"""

import hashlib
import sys
import zipfile
from pathlib import Path

import requests

HF = "https://huggingface.co/datasets/"
PV = HF + "mohanty/PlantVillage/resolve/main/"
PD = HF + "agyaatcoder/PlantDoc/resolve/main/data/"
KNOWN = ("Corn_(maize)___Common_rust_", "Potato___Early_blight", "Tomato___Bacterial_spot")
SAMPLE = {"train": 100, "test": 40}   # photos kept per other class
DATA = Path("data")


def download(url, target):
    """Resumable download; skips a finished file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    total = int(requests.head(url, allow_redirects=True, timeout=60).headers["content-length"])
    done = target.stat().st_size if target.exists() else 0
    if done == total:
        return
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(target, "ab" if done else "wb") as out:
            for block in r.iter_content(1 << 20):
                out.write(block)
    assert target.stat().st_size == total, f"{target} is incomplete, run again to resume"


def wanted(split):
    """Every photo of the known classes; a fixed (hash-ordered) sample of each other class."""
    kept, others = [], {}
    for name in requests.get(f"{PV}splits/color_{split}.txt", timeout=60).text.splitlines():
        label = name.split("/")[2]
        if label in KNOWN:
            kept.append(name)
        elif name:
            others.setdefault(label, []).append(name)
    for names in others.values():
        names.sort(key=lambda n: hashlib.md5(n.encode()).hexdigest())
        kept += names[:SAMPLE[split]]
    return kept


def plantvillage():
    archive = DATA / "plantvillage.zip"
    download(PV + "data.zip", archive)
    (DATA / "leaf-map.json").write_bytes(requests.get(PV + "leaf_grouping/leaf-map.json", timeout=120).content)
    with zipfile.ZipFile(archive) as z:
        for split in SAMPLE:
            for name in wanted(split):
                target = DATA / "plantvillage" / split / Path(name).parent.name / Path(name).name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(name))
    archive.unlink()
    print("PlantVillage:", sum(1 for _ in (DATA / "plantvillage").rglob("*.JPG")), "photos")


def plantdoc():
    """Saves every PlantDoc photo as data/plantdoc/<its only category>/<id>.jpg; photos with several categories are skipped."""
    import pyarrow.parquet as pq
    for part in ("test-00000-of-00001", "train-00000-of-00002", "train-00001-of-00002"):
        raw, done = DATA / "plantdoc_raw" / f"{part}.parquet", DATA / "plantdoc_raw" / f"{part}.done"
        if done.exists():
            continue
        download(PD + f"{part}.parquet", raw)
        for batch in pq.ParquetFile(raw).iter_batches(batch_size=16, columns=["image_id", "image", "objects"]):
            for row in batch.to_pylist():
                categories = set(row["objects"]["category"])
                if len(categories) == 1:
                    target = DATA / "plantdoc" / categories.pop() / f"{row['image_id']}.jpg"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(row["image"]["bytes"])
        raw.unlink()
        done.touch()
    print("PlantDoc:", sum(1 for _ in (DATA / "plantdoc").rglob("*.jpg")), "photos")


if __name__ == "__main__":
    plantdoc() if "--plantdoc" in sys.argv else plantvillage()
