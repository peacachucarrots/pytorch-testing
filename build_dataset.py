# Downloads all images from CSV file urls
from pathlib import Path
import csv, hashlib
from urllib.request import Request, urlopen
from urllib.parse import urlparse, unquote

ROOT = Path("")

for csv_path in ROOT.rglob("*.csv"):
    species_dir = csv_path.parent
    print(f"Importing images for {species_dir.name}...")
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, 1):
            url = (row.get("image_url") or "").strip()
            if not url:
                continue

            path = unquote(urlparse(url).path)
            ext = Path(path).suffix.lower() or ".jpg"

            uniq = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
            dest = species_dir / f"{i:06d}_{uniq}{ext}"

            if dest.exists():
                continue
            try:
                req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urlopen(req, timeout=25) as resp:
                    data = resp.read()
                if data:
                    dest.write_bytes(data)
            except Exception:
                print(" failed", url)