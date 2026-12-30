"""Hermetic tests for ``parapix stamp`` (WO-037)."""

import hashlib
import json
import urllib.error
import urllib.request

import parapix
import parapix.cli as cli
import parapix.stamp as stamp_mod


def test_stamp_and_verify_no_network(tmp_path, capsys, monkeypatch):
    def _no_network(*args, **kwargs):
        raise AssertionError("network must not be called without --ots")

    monkeypatch.setattr(urllib.request, "urlopen", _no_network)

    target = tmp_path / "prereg.json"
    target.write_text('{"hypothesis": "edge"}\n', encoding="utf-8")
    expected_sha = hashlib.sha256(target.read_bytes()).hexdigest()

    assert cli.main(["stamp", str(target)]) == 0
    out = capsys.readouterr().out
    assert f"sha256: {expected_sha}" in out

    stamp_file = tmp_path / "prereg.json.stamp.json"
    assert stamp_file.exists()
    data = json.loads(stamp_file.read_text(encoding="utf-8"))
    assert data["file"] == "prereg.json"
    assert data["sha256"] == expected_sha
    assert data["parapix_version"] == parapix.__version__
    assert data["utc"].endswith("Z")

    # Verify passes when unchanged
    assert cli.main(["stamp", str(target), "--verify"]) == 0
    verify_out = capsys.readouterr().out
    assert "VERIFIED:" in verify_out
    assert expected_sha in verify_out

    # Modify file -> verify fails with exit 2 and MISMATCH
    target.write_text('{"hypothesis": "tampered"}\n', encoding="utf-8")
    assert cli.main(["stamp", str(target), "--verify"]) == 2
    mismatch_out = capsys.readouterr().out
    assert "MISMATCH:" in mismatch_out


def test_stamp_verify_missing_stamp_file(tmp_path, capsys):
    target = tmp_path / "data.csv"
    target.write_text("0.01\n", encoding="utf-8")
    assert cli.main(["stamp", str(target), "--verify"]) == 2
    err = capsys.readouterr().err
    assert "stamp file does not exist" in err


def test_stamp_ots_success_mocked(tmp_path, capsys, monkeypatch):
    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"\x00OpenTimestamps\x00mock-proof"

    called = {}

    def _fake_urlopen(req, timeout=None):
        called["url"] = req.full_url
        called["data"] = req.data
        called["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    target = tmp_path / "artifact.json"
    target.write_bytes(b"hello-parapix")
    assert cli.main(["stamp", str(target), "--ots"]) == 0
    out = capsys.readouterr().out

    assert called["url"] == stamp_mod.DEFAULT_OTS_URL
    assert called["data"] == hashlib.sha256(b"hello-parapix").digest()
    assert (tmp_path / "artifact.json.stamp.json").exists()
    ots_file = tmp_path / "artifact.json.ots"
    assert ots_file.exists()
    assert ots_file.read_bytes() == b"\x00OpenTimestamps\x00mock-proof"
    assert "ots_proof:" in out


def test_stamp_ots_failure_still_writes_stamp(tmp_path, capsys, monkeypatch):
    def _fail_urlopen(req, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)

    target = tmp_path / "artifact.json"
    target.write_bytes(b"hello-offline")
    assert cli.main(["stamp", str(target), "--ots"]) == 0
    captured = capsys.readouterr()
    assert (tmp_path / "artifact.json.stamp.json").exists()
    assert not (tmp_path / "artifact.json.ots").exists()
    assert "ots: FAILED" in captured.err
    assert "local stamp was still written" in captured.err
