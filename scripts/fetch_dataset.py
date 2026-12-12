from pathlib import Path
from urllib.request import Request, urlopen
import argparse
import hashlib
import json
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Verified from the official RepOD file metadata page:
# https://repod.icm.edu.pl/file.xhtml?fileId=65295&version=1.0
FILES = {
    "Results.tab": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/65295",
        "md5": None,
        "required": True,
    },
    "Readme.txt": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/65299",
        "md5": "fbeffa25e1a722e4ba2e09fbb9fc885d",
        "required": False,
    },
    "Ocular_Redness.zip": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/62890",
        "md5": "cc6e7654db4c9c071d4cccf8d0163af1",
        "required": False,
    },
    "Tear_Meniscus_Height.zip": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/62892",
        "md5": "383eaa662a04acd91e72ddb20a2f7dfb",
        "required": False,
    },
    "Meibography.zip": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/62889",
        "md5": "bb6693d31d7b560568687ca22da92849",
        "required": False,
    },
    # Large video/frame archives intentionally not downloaded by default:
    "Lipid_Layer.zip": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/62888",
        "md5": "5ac4fbe9e6e4d07557e8dcbf9b7348fc",
        "required": False,
    },
    "NIKBUT.zip": {
        "url": "https://repod.icm.edu.pl/api/access/datafile/65293",
        "md5": "2a42ca063110697c0d58fae5cc121e9d",
        "required": False,
    },
}

# File IDs and MD5 hashes were verified against the published RepOD file metadata pages.

def md5_file(path, chunk_size=1024 * 1024):
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

def download(url, target, expected_md5=None, retries=3):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    headers = {"User-Agent": "DryEyeResearchPrototype/1.0 (dataset downloader)"}
    for attempt in range(1, retries + 1):
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=90) as response, tmp.open("wb") as out:
                total = response.headers.get("Content-Length")
                total = int(total) if total and total.isdigit() else None
                got = 0
                while True:
                    block = response.read(1024 * 256)
                    if not block:
                        break
                    out.write(block)
                    got += len(block)
                    if total:
                        print(f"\r  {target.name}: {got/total:6.1%}", end="", flush=True)
            print()
            if tmp.stat().st_size < 100:
                raise RuntimeError(f"Downloaded file is unexpectedly small ({tmp.stat().st_size} bytes).")
            if expected_md5:
                actual = md5_file(tmp)
                if actual.lower() != expected_md5.lower():
                    raise RuntimeError(f"MD5 mismatch: expected {expected_md5}, got {actual}")
            tmp.replace(target)
            print(f"  Saved {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")
            return True
        except Exception as exc:
            print(f"\n  Attempt {attempt}/{retries} failed for {target.name}: {exc}")
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            if attempt < retries:
                time.sleep(attempt * 2)
    return False

def extract_zip(archive: Path) -> int:
    """Extract an image archive into data/raw/<archive stem>/, refusing unsafe paths."""
    dest = (RAW / archive.stem).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if dest not in target.parents and target != dest:
                raise RuntimeError(f"Unsafe path in {archive.name}: {member.filename}")
            if member.is_dir():
                continue
            if not target.exists():
                zf.extract(member, dest)
            count += 1
    return count

def main():
    parser = argparse.ArgumentParser(description="Download the official dry-eye dataset from RepOD.")
    parser.add_argument("--include-images", action="store_true",
                        help="Also download Ocular_Redness, Tear_Meniscus_Height and Meibography ZIPs.")
    parser.add_argument("--include-large", action="store_true",
                        help="Also download large Lipid_Layer and NIKBUT archives (NIKBUT is ~3.2 GB).")
    parser.add_argument("--force", action="store_true", help="Re-download files that already exist.")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    selected = ["Results.tab", "Readme.txt"]
    if args.include_images:
        selected += ["Ocular_Redness.zip", "Tear_Meniscus_Height.zip", "Meibography.zip"]
    if args.include_large:
        selected += ["Lipid_Layer.zip", "NIKBUT.zip"]

    manifest = {
        "dataset_title": "Dry eye disease diagnosis based on criteria recommended in Dry Eye Workshop II report",
        "doi": "10.18150/TT8JVD",
        "landing_page": "https://repod.icm.edu.pl/dataset.xhtml?persistentId=doi:10.18150/TT8JVD",
        "license": "CC BY 4.0 (RepOD landing page); the deposited Readme.txt states CC0 1.0",
        "downloaded_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": {},
    }

    failures = []
    for name in selected:
        item = FILES[name]
        target = RAW / name
        if target.exists() and not args.force:
            print(f"Already exists, skipping: {target.name}")
            if item.get("md5"):
                actual = md5_file(target)
                print(f"  MD5: {actual} ({'OK' if actual == item['md5'] else 'CHECK'})")
            manifest["files"][name] = {"path": str(target.relative_to(ROOT)), "status": "already_present"}
            continue
        print(f"Downloading {name} from {item['url']}")
        ok = download(item["url"], target, item.get("md5"))
        manifest["files"][name] = {
            "path": str(target.relative_to(ROOT)) if ok else None,
            "url": item["url"],
            "status": "downloaded" if ok else "failed",
            "md5": md5_file(target) if ok else None,
        }
        if not ok:
            failures.append(name)

    for name in selected:
        archive = RAW / name
        if archive.suffix.lower() == ".zip" and archive.exists() and name not in failures:
            n = extract_zip(archive)
            manifest["files"][name]["extracted_files"] = n
            print(f"Extracted {n} files from {name} -> data/raw/{archive.stem}/")

    manifest_path = ROOT / "reports" / "download_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest saved to {manifest_path.relative_to(ROOT)}")
    if failures:
        print("Some downloads failed:", ", ".join(failures))
        print("Check internet access / repository availability and rerun the same command.")
    else:
        print("Requested downloads completed.")
    print("\nNext command:")
    print("  python scripts/eda.py --input data/raw/Results.tab")

if __name__ == "__main__":
    main()
