"""Extract the photographs from WhatsApp chat exports, skipping the conversation.

Do not replace this with `unzip` or `zipfile`. The exports past 4 GiB carry a
central directory that stops at the 4 GiB mark: both tools list what it declares
and report nothing wrong, and `Registro Fotografico.zip` loses 842 of its 2265
photographs that way. So this walks the local file headers in file order instead.

Every entry is stored with a data descriptor, which means the sizes in its header
are zero and the only way to find where it ends is to look for the descriptor
itself. A descriptor signature can also occur by chance inside a JPEG, so one is
accepted only when the size it declares equals the distance walked and the CRC-32
of those bytes matches -- which also proves the photograph arrived intact.

Only photographs are written. `_chat.txt`, PDFs and stickers are left in the zip.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import mmap
import struct
import zlib
from pathlib import Path

LOCAL_HEADER = b"PK\x03\x04"
DATA_DESCRIPTOR = b"PK\x07\x08"
CENTRAL_HEADER = b"PK\x01\x02"
DEFLATE = 8
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".heic", ".heif", ".png"}
REPORT_COLUMNS = ["file_name", "source_zip", "sha256", "bytes", "status"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, action="append", required=True, help="Repeatable, one per export.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/registro_fotografico"))
    parser.add_argument("--report", type=Path, default=Path("runs/reports/extract_registro_fotografico.csv"))
    return parser.parse_args()


def entry_crc(data: bytes, method: int) -> int:
    """CRC-32 of the uncompressed content, which is what the descriptor declares."""
    return zlib.crc32(zlib.decompress(data, -15) if method == DEFLATE else data)


def find_entry_end(archive: mmap.mmap, start: int, method: int) -> tuple[int, int] | None:
    """Return (end of data, position after the descriptor), or None if no descriptor validates."""
    search_from = start
    while True:
        candidate = archive.find(DATA_DESCRIPTOR, search_from)
        if candidate < 0:
            return None
        crc, compressed_size, _ = struct.unpack("<III", archive[candidate + 4:candidate + 16])
        if compressed_size == candidate - start and entry_crc(archive[start:candidate], method) == crc:
            return candidate, candidate + 16
        search_from = candidate + 4


def iter_entries(archive: mmap.mmap):
    """Yield (name, method, data start, data end) for every entry, in file order."""
    position = 0
    while archive[position:position + 4] == LOCAL_HEADER:
        method = struct.unpack("<H", archive[position + 8:position + 10])[0]
        name_length, extra_length = struct.unpack("<HH", archive[position + 26:position + 30])
        name = archive[position + 30:position + 30 + name_length].decode("utf-8", "replace")
        start = position + 30 + name_length + extra_length
        bounds = find_entry_end(archive, start, method)
        if bounds is None:
            raise ValueError(f"{name}: no valid data descriptor after byte {start}")
        yield name, method, start, bounds[0]
        position = bounds[1]
    if archive[position:position + 4] != CENTRAL_HEADER:
        raise ValueError(f"walk stopped at byte {position}, which is neither an entry nor the central directory")


def is_photo(name: str) -> bool:
    return Path(name).suffix.lower() in PHOTO_EXTENSIONS and "STICKER" not in name.upper()


def extract(zip_path: Path, output: Path, seen: dict[str, str]) -> list[dict]:
    rows = []
    with zip_path.open("rb") as file:
        archive = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        for name, method, start, end in iter_entries(archive):
            safe_name = Path(name).name
            if not is_photo(safe_name):
                rows.append({"file_name": safe_name, "source_zip": zip_path.name, "sha256": "",
                             "bytes": end - start, "status": "skipped_not_a_photo"})
                continue
            if method != 0:
                raise ValueError(f"{safe_name}: expected a stored entry, got compression method {method}")
            data = archive[start:end]
            sha256 = hashlib.sha256(data).hexdigest()
            if sha256 in seen:
                status = f"duplicate_of:{seen[sha256]}"
            else:
                (output / safe_name).write_bytes(data)
                seen[sha256] = safe_name
                status = "extracted"
            rows.append({"file_name": safe_name, "source_zip": zip_path.name, "sha256": sha256,
                         "bytes": end - start, "status": status})
    return rows


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    seen: dict[str, str] = {}
    rows: list[dict] = []
    for zip_path in args.zip:
        zip_rows = extract(zip_path, args.output, seen)
        rows.extend(zip_rows)
        written = sum(row["status"] == "extracted" for row in zip_rows)
        print(f"{zip_path.name}: {len(zip_rows)} entries, {written} new photographs")

    with args.report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(seen)} unique photographs in {args.output}, report at {args.report}")


if __name__ == "__main__":
    main()
