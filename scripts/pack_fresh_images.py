#!/usr/bin/env python3
"""Bundle exactly the images listed in dataset/splits/*.txt into dataset/fresh_images.zip for upload to Google Drive."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMGS = ROOT / "dataset" / "imgs"
OUT = ROOT / "dataset" / "fresh_images.zip"


def main():
    rels = sorted({r for p in sorted((ROOT / "dataset" / "splits").glob("*.txt")) for r in p.read_text().split()})
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_STORED) as z:  # JPEGs are already compressed
        for r in rels:
            z.write(IMGS / r, arcname=r)
    print(f"wrote {OUT} ({len(rels)} images, {OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
