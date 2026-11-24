"""
Read individual EHUNAM .mat files directly out of the Figshare download
(28541225.zip -> EHUNAM.zip -> *.mat) without extracting 72 GB.

The inner EHUNAM.zip is *stored* inside the outer zip, and its members are
Deflate64-compressed (method 9), which Python's zipfile cannot read.
We locate each member's raw bytes by offset and inflate them with `inflate64`
(pip install inflate64).

Usage:
    from ehunam_zip import EhunamZip
    z = EhunamZip(r"C:\\Users\\jbui1\\Downloads\\28541225.zip")
    names = z.names()
    mat_bytes = z.read("MC1_05_1_HAR_a_W_#_#_01.mat")
    z.extract(names_subset, "data/mat_files")   # cache a subset on disk
"""

import io
import struct
import zipfile
from pathlib import Path

import inflate64


class _OffsetFile(io.RawIOBase):
    """Seekable read-only view of bytes [offset, offset + size) in a file."""

    def __init__(self, path, offset, size):
        self.f = open(path, "rb")
        self.off = offset
        self.size = size
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, p, whence=0):
        self.pos = {0: p, 1: self.pos + p, 2: self.size + p}[whence]
        return self.pos

    def readinto(self, b):
        n = max(0, min(len(b), self.size - self.pos))
        self.f.seek(self.off + self.pos)
        data = self.f.read(n)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _data_offset(fileobj, header_offset):
    """Offset of a member's data, skipping its local file header."""
    fileobj.seek(header_offset)
    header = fileobj.read(30)
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return header_offset + 30 + name_len + extra_len


class EhunamZip:

    def __init__(self, outer_zip_path, inner_name="EHUNAM.zip"):
        self.path = str(outer_zip_path)
        outer = zipfile.ZipFile(self.path)
        info = outer.getinfo(inner_name)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{inner_name} must be stored (uncompressed) in the outer zip")
        with open(self.path, "rb") as f:
            self.inner_offset = _data_offset(f, info.header_offset)
        self.inner_view = io.BufferedReader(
            _OffsetFile(self.path, self.inner_offset, info.file_size)
        )
        self.inner = zipfile.ZipFile(self.inner_view)
        self._infos = {i.filename: i for i in self.inner.infolist()}

    def names(self):
        return list(self._infos)

    def size(self, name):
        return self._infos[name].file_size

    def read(self, name):
        info = self._infos[name]
        start = _data_offset(self.inner_view, info.header_offset)
        self.inner_view.seek(start)
        raw = self.inner_view.read(info.compress_size)
        if info.compress_type == zipfile.ZIP_STORED:
            return raw
        if info.compress_type == 9:  # Deflate64
            data = inflate64.Inflater().inflate(raw)
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            import zlib
            data = zlib.decompress(raw, -15)
        else:
            raise NotImplementedError(f"compression {info.compress_type}")
        if len(data) != info.file_size:
            raise IOError(f"{name}: got {len(data)} bytes, expected {info.file_size}")
        return data

    def extract(self, names, out_dir, overwrite=False):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names, 1):
            target = out_dir / name
            if target.exists() and not overwrite:
                continue
            print(f"[{i}/{len(names)}] extracting {name} ({self.size(name) / 1e6:.1f} MB)")
            target.write_bytes(self.read(name))
        return out_dir
