"""Fetch a pinned EuRoC Vicon medium inner archive with validated resumable byte ranges."""

import argparse
import concurrent.futures
import hashlib
import io
import struct
import time
import zipfile
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

MIRROR = (
    "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/"
    "29d08aeb1c8d9dc5c30497cc538d9cc61f872bb7"
)
ARCHIVES = {
    "V2_02_medium": ("vicon_room2", 6013384949, 3272606682),
    "V1_02_medium": ("vicon_room1", 6042263426, 916142845),
}
CHUNK = 16 << 20


def get(url_base, outer_size, start, end):
    for attempt in range(4):
        try:
            url = url_base + f"?g9r={start}-{end}"
            req = Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=90) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end}/{outer_size}"
                ):
                    raise OSError("Unexpected partial response")
                data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Byte count mismatch")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


class Tail(io.BytesIO):
    def __init__(self, data, start):
        super().__init__(data)
        self.start = start

    def seek(self, p, whence=0):
        return super().seek(p - self.start if whence == 0 else p, whence) + self.start

    def tell(self):
        return super().tell() + self.start


def fetch(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    seq = output.stem
    room, outer_size, crc_expected = ARCHIVES[seq]
    name = f"{room}/{seq}/{seq}.zip"
    url = f"{MIRROR}/{room}.zip"
    start = outer_size - 192000
    with zipfile.ZipFile(Tail(get(url, outer_size, start, outer_size - 1), start)) as archive:
        entry = archive.getinfo(name)
    if entry.CRC != crc_expected or entry.compress_type != 8:
        raise ValueError("Mirror member identity mismatch")
    header = get(url, outer_size, entry.header_offset, entry.header_offset + 29)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid header")
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    offset = entry.header_offset + 30 + name_length + extra_length
    segdir = output.parent / (output.stem + "_segments")
    segdir.mkdir(exist_ok=True)
    offsets = list(range(0, entry.compress_size, CHUNK))

    def obtain(i):
        path = segdir / f"{i}.part"
        n = min(CHUNK, entry.compress_size - i)
        if not path.exists() or path.stat().st_size != n:
            piece = get(url, outer_size, offset + i, offset + i + n - 1)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(piece)
            temp.replace(path)
        return path

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pieces = list(pool.map(obtain, offsets))
    tmp = output.with_suffix(".partial")
    crc = 0
    dec = zlib.decompressobj(-15)
    with tmp.open("wb") as f:
        for path in pieces:
            block = dec.decompress(path.read_bytes())
            f.write(block)
            crc = zlib.crc32(block, crc)
        last = dec.flush()
        f.write(last)
        crc = zlib.crc32(last, crc)
    if crc != crc_expected or not dec.eof or tmp.stat().st_size != entry.file_size:
        raise OSError("Failed inner integrity check")
    tmp.replace(output)
    with output.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"{name} bytes={entry.file_size} CRC32={crc:08x} SHA256={sha}", flush=True)
    for path in pieces:
        path.unlink()
    segdir.rmdir()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    fetch(p.parse_args().archive)
