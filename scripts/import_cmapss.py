"""Import user-acquired NASA FD001 files without redistributing them."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read_verified_files(archive_bytes, expected):
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        nested = [name for name in archive.namelist() if Path(name).name == "CMAPSSData.zip"]
        if nested:
            if len(nested) != 1:
                raise ValueError("Ambiguous nested CMAPSS archive")
            return read_verified_files(archive.read(nested[0]), expected)
        results = {}
        for filename, checksum in expected.items():
            names = [name for name in archive.namelist() if Path(name).name == filename]
            if len(names) != 1:
                raise ValueError(f"Expected exactly one {filename}")
            info = archive.getinfo(names[0])
            if info.file_size > 20_000_000:
                raise ValueError("Unexpectedly large FD001 member")
            raw = archive.read(names[0])
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {filename}; no files imported")
            results[filename] = raw
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    expected = json.loads((ROOT / "data/cmapss/checksums.json").read_text(encoding="utf-8"))
    files = read_verified_files(args.archive.read_bytes(), expected)
    for filename, raw in files.items():
        (ROOT / "data/cmapss" / filename).write_bytes(raw)
    print("Imported three verified local FD001 inputs. Review DATA_PROVENANCE.md before use.")

if __name__ == "__main__":
    main()
