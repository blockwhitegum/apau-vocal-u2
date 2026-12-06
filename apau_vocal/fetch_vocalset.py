"""Selective VocalSet downloads through the ZIP central directory and HTTP ranges."""

from __future__ import annotations

import csv
import json
import re
import stat
import struct
import tempfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from urllib.request import Request, urlopen

import numpy as np

from .chimera_dsp import analyze_audio, summarize_track

VOCALSET11_URL = "https://zenodo.org/records/1442513/files/VocalSet11.zip?download=1"
ANNOTATED_VOCALSET_URL = "https://zenodo.org/records/7061507/files/Annotated%20VocalSet.zip?download=1"
ARCHIVES = {"vocalset11": VOCALSET11_URL, "annotated": ANNOTATED_VOCALSET_URL}

_END = struct.Struct("<4s4H2IH")
_END64 = struct.Struct("<4sQ2H2I4Q")
_LOCATOR64 = struct.Struct("<4sIQI")
_CENTRAL = struct.Struct("<4s6H3I5H2I")
_LOCAL = struct.Struct("<4s5H3I2H")
_CHUNK = 65536
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ZipMember:
    name: str
    name_bytes: bytes
    compressed_size: int
    size: int
    crc32: int
    method: int
    flags: int
    header_offset: int
    unix_mode: int

    @property
    def is_dir(self) -> bool:
        return self.name.endswith("/")


def _zip64_fields(extra: bytes, size: int, compressed: int, offset: int, disk: int) -> tuple[int, int, int, int]:
    fields = [size, compressed, offset, disk]
    limits = [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF]
    if all(value != limit for value, limit in zip(fields, limits)):
        return size, compressed, offset, disk
    i = 0
    while i + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, i)
        data = extra[i + 4:i + 4 + length]
        if len(data) != length:
            break
        if tag == 1:
            p = 0
            for field, (limit, width) in enumerate(zip(limits, (8, 8, 8, 4))):
                if fields[field] == limit:
                    if p + width > len(data):
                        raise ValueError("Truncated ZIP64 central directory fields")
                    fields[field] = int.from_bytes(data[p:p + width], "little")
                    p += width
            return tuple(fields)
        i += 4 + length
    raise ValueError("ZIP64 member is missing its extra fields")


class RangeZipReader:
    """Read an ordinary or ZIP64 archive from an HTTP server that supports byte ranges."""

    def __init__(self, url: str, timeout: float = 30.0):
        self.url = url
        self.timeout = timeout
        self.size = None
        with self._range(0, 0) as (stream, size):
            self._read_exact(stream, 1)
        self.size = size
        self.directory_offset, self.members = self._read_directory()

    @contextmanager
    def _range(self, start: int, end: int):
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=self.timeout) as stream:
            status = stream.getcode()
            if status != 206:
                raise ValueError(f"Server replied HTTP {status} to a byte range request. Expected HTTP 206.")
            if stream.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("Expected unencoded byte ranges")
            match = _CONTENT_RANGE.fullmatch(stream.headers.get("Content-Range", "").strip())
            if match is None:
                raise ValueError("Missing or invalid Content-Range")
            a, b, size = map(int, match.groups())
            if (a, b) != (start, end) or end >= size or (self.size is not None and self.size != size):
                raise ValueError("Unexpected Content-Range for ZIP archive")
            yield stream, size

    @staticmethod
    def _read_exact(stream, size: int) -> bytes:
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            part = stream.read(min(remaining, _CHUNK))
            if not part:
                break
            chunks.append(part)
            remaining -= len(part)
        data = b"".join(chunks)
        if len(data) != size or stream.read(1):
            raise ValueError(f"HTTP range body length differs from Content-Range: got {len(data)}, expected {size}")
        return data

    def _read(self, start: int, size: int) -> bytes:
        if start < 0 or size < 0 or start + size > self.size:
            raise ValueError("ZIP record lies outside the archive")
        if size == 0:
            return b""
        with self._range(start, start + size - 1) as (stream, _):
            return self._read_exact(stream, size)

    def _read_directory(self) -> tuple[int, dict[str, ZipMember]]:
        tail_start = max(0, self.size - 65535 - _END.size)
        tail = self._read(tail_start, self.size - tail_start)
        index = len(tail)
        while (index := tail.rfind(b"PK\x05\x06", 0, index)) >= 0:
            if index + _END.size <= len(tail):
                _, disk, cd_disk, disk_entries, entries, length, start, comment = _END.unpack_from(tail, index)
                if index + _END.size + comment == len(tail):
                    break
        else:
            raise ValueError("ZIP end of central directory was not found")
        end_position = tail_start + index
        if (disk, cd_disk) != (0, 0) or disk_entries != entries:
            raise ValueError("Multi-disk ZIP archives are unsupported")
        if entries == 0xFFFF or length == 0xFFFFFFFF or start == 0xFFFFFFFF:
            locator = self._read(end_position - _LOCATOR64.size, _LOCATOR64.size)
            signature, disk, record, disks = _LOCATOR64.unpack(locator)
            if signature != b"PK\x06\x07" or disk != 0 or disks != 1 or record + _END64.size > end_position:
                raise ValueError("Invalid ZIP64 locator or multi-disk ZIP archive")
            signature, record_size, _, _, disk, cd_disk, disk_entries, entries, length, start = _END64.unpack(
                self._read(record, _END64.size)
            )
            if signature != b"PK\x06\x06" or record_size < 44 or (disk, cd_disk) != (0, 0) or disk_entries != entries:
                raise ValueError("Invalid ZIP64 end of central directory")
            end_position = record
        if start + length > end_position or entries > length // _CENTRAL.size:
            raise ValueError("Invalid ZIP central directory bounds")
        directory = tail[start - tail_start:start - tail_start + length] if start >= tail_start else self._read(start, length)
        members = {}
        cursor = 0
        for _ in range(entries):
            if cursor + _CENTRAL.size > len(directory):
                raise ValueError("Truncated ZIP central directory")
            values = _CENTRAL.unpack_from(directory, cursor)
            signature, made_by, _, flags, method, _, _, crc, compressed, size, n, e, c, disk, _, attrs, offset = values
            data_at = cursor + _CENTRAL.size
            cursor = data_at + n + e + c
            if signature != b"PK\x01\x02" or cursor > len(directory):
                raise ValueError("Invalid ZIP central directory entry")
            name_bytes = directory[data_at:data_at + n]
            extra = directory[data_at + n:data_at + n + e]
            size, compressed, offset, disk = _zip64_fields(extra, size, compressed, offset, disk)
            name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437")
            if disk != 0 or offset + _LOCAL.size > start or not name or name in members:
                raise ValueError(f"Invalid or duplicate ZIP member {name!r}")
            members[name] = ZipMember(name, name_bytes, compressed, size, crc, method, flags, offset,
                                      attrs >> 16 if made_by >> 8 == 3 else 0)
        return start, members

    def names(self) -> list[str]:
        """Return file names in ZIP directory order."""
        return [name for name, member in self.members.items() if not member.is_dir]

    def _data_start(self, member: ZipMember) -> int:
        local = _LOCAL.unpack(self._read(member.header_offset, _LOCAL.size))
        signature, _, flags, method, _, _, _, _, _, name_length, extra_length = local
        name_start = member.header_offset + _LOCAL.size
        data_start = name_start + name_length + extra_length
        if (signature != b"PK\x03\x04" or flags != member.flags or method != member.method
                or data_start + member.compressed_size > self.directory_offset
                or self._read(name_start, name_length) != member.name_bytes):
            raise ValueError(f"Local ZIP header differs from the directory for {member.name!r}")
        return data_start

    def _write_member(self, member: ZipMember, output) -> None:
        if member.flags & 0x41 or member.method not in {0, 8}:
            raise ValueError(f"Unsupported ZIP encryption or compression for {member.name!r}")
        start = self._data_start(member)
        decoder = zlib.decompressobj(-zlib.MAX_WBITS) if member.method == 8 else None
        crc = count = 0

        def write(data: bytes) -> None:
            nonlocal crc, count
            count += len(data)
            if count > member.size:
                raise ValueError(f"ZIP member exceeds its declared size: {member.name!r}")
            crc = zlib.crc32(data, crc)
            output.write(data)

        remaining = member.compressed_size
        if remaining:
            with self._range(start, start + remaining - 1) as (stream, _):
                while remaining:
                    chunk = stream.read(min(remaining, _CHUNK))
                    if not chunk:
                        raise ValueError(f"Truncated ZIP member {member.name!r}")
                    remaining -= len(chunk)
                    if decoder is None:
                        write(chunk)
                    else:
                        while chunk:
                            write(decoder.decompress(chunk, _CHUNK))
                            if decoder.unused_data:
                                raise ValueError(f"Unexpected data after deflate stream for {member.name!r}")
                            chunk = decoder.unconsumed_tail
                if stream.read(1):
                    raise ValueError("HTTP range body exceeded Content-Range")
        if (decoder is not None and not decoder.eof) or count != member.size or crc != member.crc32:
            raise ValueError(f"ZIP size or CRC32 verification failed for {member.name!r}")

    def extract(self, name: str, out_dir: str | Path) -> Path:
        """Extract one regular file and publish it only after CRC32 verification."""
        member = self.members[name]
        parts = name.split("/")
        if (member.is_dir or stat.S_ISLNK(member.unix_mode)
                or any(part in {"", ".", ".."} or re.search(r'[\\:<>"|?*\x00-\x1f]', part) or part.endswith((" ", "."))
                       for part in parts)):
            raise ValueError(f"Unsafe ZIP member path {name!r}")
        root = Path(out_dir).resolve()
        target = root.joinpath(*parts)
        if not target.resolve().is_relative_to(root) or any(PureWindowsPath(part).is_reserved() for part in parts):
            raise ValueError(f"Unsafe ZIP member path {name!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".vocalset-", delete=False) as output:
                temp = Path(output.name)
                self._write_member(member, output)
            temp.replace(target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return target


def profile_candidates(wav_dir: str | Path, out_csv: str | Path, body_gender: str = "male") -> list[dict]:
    """Write curation measurements to a CSV and its companion JSON."""
    root = Path(wav_dir)
    if not root.is_dir():
        raise ValueError(f"WAV directory does not exist: {root}")
    out = Path(out_csv)
    fields = [
        "file", "duration_sec", "sung_sec", "voiced_fraction", "median_f0_hz", "midi", "low_midi", "high_midi",
        "F1_hz", "F2_hz", "F3_hz", "vowel", "vowel_sure", "press", "ring", "breath", "grit",
        "nhrLow", "nhrHigh", "sub", "vibRate", "vibExtent", "break_count", "breaks",
    ]
    rows = []
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    for path in paths:
        track = analyze_audio(path, body_gender=body_gender)
        summary = summarize_track(track)
        sung = track.sung
        voiced = track.f0 > 0
        median_f0 = float(np.median(track.f0[voiced])) if np.any(voiced) else None
        offset = float(np.flatnonzero(sung)[0] * track.hop) if np.any(sung) else 0.0
        summary = summary or {}
        breaks = [{**item, "t": item["t"] + offset} for item in summary.get("breaks", [])]
        row = {
            "file": path.relative_to(root).as_posix(), "duration_sec": track.duration,
            "sung_sec": summary.get("seconds", 0.0), "voiced_fraction": float(voiced.mean()) if track.n else 0.0,
            "median_f0_hz": median_f0, "low_midi": summary.get("low"), "high_midi": summary.get("high"),
            "break_count": len(breaks), "breaks": breaks, "vowel": summary.get("vowel", ""),
        }
        for key in ("midi", "press", "ring", "breath", "grit", "vibRate", "vibExtent"):
            row[key] = summary.get(key)
        for key in ("nhrLow", "nhrHigh", "sub", "sure"):
            row["vowel_sure" if key == "sure" else key] = float(np.median(getattr(track, key)[voiced])) if median_f0 else None
        for i, formant in enumerate(track.formants.T, 1):
            valid = formant > 0
            row[f"F{i}_hz"] = float(np.median(formant[valid])) if np.any(valid) else None
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({**row, "breaks": json.dumps(row["breaks"], ensure_ascii=False)} for row in rows)
    out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows
