import hashlib

import pytest

from ctp.data import download


def test_download_file_writes_content_and_is_idempotent(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"hello world"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_get(url, stream=False, timeout=None):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(download.requests, "get", fake_get)

    dest = tmp_path / "sub" / "file.txt"
    digest = hashlib.sha256(b"hello world").hexdigest()

    first = download.download_file("http://example.test/f", dest, sha256=digest)
    assert first.read_bytes() == b"hello world"
    assert len(calls) == 1

    # Second call must not hit the network again.
    download.download_file("http://example.test/f", dest, sha256=digest)
    assert len(calls) == 1


def test_download_file_rejects_a_checksum_mismatch_and_leaves_no_file(tmp_path, monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"corrupted"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(download.requests, "get", lambda url, stream=False, timeout=None: FakeResponse())

    dest = tmp_path / "file.txt"
    with pytest.raises(ValueError, match="checksum"):
        download.download_file("http://example.test/f", dest, sha256="0" * 64)

    assert not dest.exists()
    assert not dest.with_suffix(dest.suffix + ".part").exists()
