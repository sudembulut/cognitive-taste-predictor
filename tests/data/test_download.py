import hashlib
import io
import tarfile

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


def _make_tarball(members: dict[str, bytes]) -> bytes:
    """Build an in-memory .tar.gz whose entries are `{member_path: content}`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _wine_member(filename: str) -> str:
    return f"{download.CHEMSENSE_MEMBER_DIR}/{filename}"


class _FakeChemsenseResponse:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        pass


def test_download_chemsense_extracts_expected_txt_files_only(tmp_path, monkeypatch):
    tarball = _make_tarball(
        {
            _wine_member("sample-a.txt"): b"trace a",
            _wine_member("sample-b.txt"): b"trace b",
            _wine_member("README.md"): b"not a trace",
            "unrelated/path/other.txt": b"not wine data",
        }
    )

    calls = []

    def fake_get(url, timeout=None):
        calls.append(url)
        return _FakeChemsenseResponse(tarball)

    monkeypatch.setattr(download.requests, "get", fake_get)

    target = download.download_chemsense(raw_dir=tmp_path)

    assert len(calls) == 1
    assert target == tmp_path / "chemsense_red_wines"
    assert (target / "sample-a.txt").read_bytes() == b"trace a"
    assert (target / "sample-b.txt").read_bytes() == b"trace b"
    assert not (target / "README.md").exists()
    assert not (target / "other.txt").exists()
    assert sorted(p.name for p in target.glob("*.txt")) == ["sample-a.txt", "sample-b.txt"]

    staging = tmp_path / "chemsense_red_wines.part"
    assert not staging.exists()


def test_download_chemsense_second_call_issues_no_network_request(tmp_path, monkeypatch):
    target = tmp_path / "chemsense_red_wines"
    target.mkdir(parents=True)
    (target / "sample-a.txt").write_bytes(b"trace a")

    def fake_get(url, timeout=None):
        raise AssertionError("network should not be hit when target already exists")

    monkeypatch.setattr(download.requests, "get", fake_get)

    result = download.download_chemsense(raw_dir=tmp_path)
    assert result == target


def test_download_chemsense_failure_mid_extraction_leaves_no_directories(tmp_path, monkeypatch):
    tarball = _make_tarball(
        {
            _wine_member("sample-a.txt"): b"trace a",
            _wine_member("sample-b.txt"): b"trace b",
        }
    )

    def fake_get(url, timeout=None):
        return _FakeChemsenseResponse(tarball)

    monkeypatch.setattr(download.requests, "get", fake_get)

    real_tarfile_open = download.tarfile.open

    class _ExplodingArchive:
        """Wraps a real, freshly opened archive but fails partway through extraction."""

        def __init__(self, archive):
            self._archive = archive
            self._extract_calls = 0

        def getmembers(self):
            return self._archive.getmembers()

        def extractfile(self, member):
            self._extract_calls += 1
            if self._extract_calls > 1:
                raise RuntimeError("simulated failure mid-extraction")
            return self._archive.extractfile(member)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._archive.close()
            return False

    def fake_tarfile_open(*args, **kwargs):
        return _ExplodingArchive(real_tarfile_open(*args, **kwargs))

    monkeypatch.setattr(download.tarfile, "open", fake_tarfile_open)

    with pytest.raises(RuntimeError, match="simulated failure"):
        download.download_chemsense(raw_dir=tmp_path)

    target = tmp_path / "chemsense_red_wines"
    staging = tmp_path / "chemsense_red_wines.part"
    assert not target.exists()
    assert not staging.exists()
