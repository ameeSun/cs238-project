"""Inspect uncompressed remote tar archives with bounded HTTP range requests."""

import hashlib
import io
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


class RangeReader(io.RawIOBase):
    def __init__(self, url: str, max_bytes: int) -> None:
        if not url.startswith("https://") or not url.endswith(".tar"):
            raise ValueError("Expected an HTTPS uncompressed .tar archive")
        self.url, self.max_bytes = url, max_bytes
        self.position = 0
        self.received = 0
        self.etag: Optional[str] = None
        self.size: Optional[int] = None

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence not in (0, 1):
            raise ValueError("Only absolute/relative seeking is supported")
        position = offset if whence == 0 else self.position + offset
        if position < 0:
            raise ValueError("Negative archive offset")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if size < 0 or self.received + size > self.max_bytes:
            raise ValueError("Remote archive download budget exceeded")
        if size == 0:
            return b""
        if self.size is not None:
            size = min(size, self.size - self.position)
            if size <= 0:
                return b""
        start, end = self.position, self.position + size - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        request = urllib.request.Request(self.url, headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            expected = f"bytes {start}-{end}/"
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                raise RuntimeError("Server did not honor byte ranges; refusing a full archive download")
            self.size = int(response.headers["Content-Range"].split("/")[1])
            etag = response.headers.get("ETag")
            if self.etag and etag != self.etag:
                raise RuntimeError("Archive changed during retrieval")
            self.etag = etag
            data = response.read(size + 1)
        if len(data) != size:
            raise RuntimeError("Incomplete or oversized HTTP range response")
        self.position += size
        self.received += size
        return data


def inspect_archive(url: str, max_bytes: int = 1024 * 1024) -> List[Dict[str, Any]]:
    reader = RangeReader(url, max_bytes)
    with tarfile.open(fileobj=reader, mode="r:") as archive:
        return [{"name": member.name, "size": member.size, "step": int(match.group(1))}
                for member in archive if member.isfile()
                if (match := re.fullmatch(r"model_(\d+)\.gz", Path(member.name).name))]


def retrieve(url: str, member_name: str, output: Path,
             max_bytes: int = 32 * 1024 * 1024) -> Dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not re.fullmatch(r"model_\d+\.gz", Path(member_name).name):
        raise ValueError("Select a model_<step>.gz checkpoint, not an archive metadata sidecar")
    reader = RangeReader(url, max_bytes)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=reader, mode="r:") as archive:
            # Iteration stops at the requested member rather than downloading payloads.
            for member in archive:
                if member.name != member_name:
                    continue
                if not member.isfile() or member.size > max_bytes:
                    raise ValueError("Requested member is not a bounded regular file")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("Cannot read archive member")
                with temporary.open("xb") as target:
                    digest = hashlib.sha256()
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)
                        digest.update(chunk)
                temporary.rename(output)
                return {"source": url, "member": member_name, "sha256": digest.hexdigest(),
                        "path": str(output), "bytes_transferred": reader.received,
                        "archive_etag": reader.etag}
        raise ValueError(f"Checkpoint member not found: {member_name}")
    finally:
        if temporary.exists():
            temporary.unlink()
