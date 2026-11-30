"""Extract just the designated EuRoC archive from the pinned mirror, with CRC verification."""
import io
import struct
import sys
import zlib
import zipfile
from pathlib import Path

import requests

URL = ("https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/"
       "29d08aeb1c8d9dc5c30497cc538d9cc61f872bb7/vicon_room2.zip")
NAME = "vicon_room2/V2_01_easy/V2_01_easy.zip"


def get_range(start, end):
    response = requests.get(URL + f"?g9r={start}-{end}", headers={"Range": f"bytes={start}-{end}"},
                            stream=True, timeout=(20, 100))
    response.raise_for_status()
    if response.status_code != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
        response.close()
        raise IOError("Unexpected server byte range")
    return response


class Tail(io.BytesIO):
    def __init__(self, data, offset):
        super().__init__(data)
        self.offset = offset

    def seek(self, p, whence=0):
        if whence == 0:
            p -= self.offset
        return super().seek(p, whence) + self.offset

    def tell(self):
        return super().tell() + self.offset


def main(output):
    size = 6013384949
    tail_start = size - 192000
    with get_range(tail_start, size - 1) as r, zipfile.ZipFile(Tail(r.content, tail_start)) as z:
        member = z.getinfo(NAME)
    pos = member.header_offset
    with get_range(pos, pos + 29) as r:
        header = r.content
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    n, ext = struct.unpack_from("<HH", header, 26)
    pos += 30 + n + ext
    crc = 0
    if member.compress_type not in (0, 8):
        raise ValueError(member.compress_type)
    inflate = zlib.decompressobj(-15) if member.compress_type == 8 else None
    tmp = output.with_suffix(".partial")
    with get_range(pos, pos + member.compress_size - 1) as r, tmp.open("wb") as f:
        for raw in r.iter_content(1 << 20):
            block = inflate.decompress(raw) if inflate else raw
            f.write(block)
            crc = zlib.crc32(block, crc)
        if inflate:
            block = inflate.flush()
            f.write(block)
            crc = zlib.crc32(block, crc)
    if crc != member.CRC or tmp.stat().st_size != member.file_size:
        raise IOError("ZIP member integrity mismatch")
    tmp.replace(output)
    print(NAME, output.stat().st_size, hex(crc), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
