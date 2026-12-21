import asyncio
import hashlib
from io import BytesIO
import struct
import subprocess
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import futronic
from backend.windows import futronic_capture

ORIGIN = "http://127.0.0.1:8000"
HEADERS = {"Origin": ORIGIN, "X-RidgeVision-Capture": "FS88H"}


@pytest.fixture
def scanner(monkeypatch):
    app = FastAPI()
    app.include_router(futronic.router)
    capture = AsyncMock(return_value=futronic._png(struct.pack("<II", 2, 1) + b"\x01\xfe"))
    monkeypatch.setattr(futronic, "_capture", capture)
    return app, capture


@pytest.mark.parametrize("peer,host,headers", [
    ("127.0.0.1", ORIGIN, {}),
    ("127.0.0.1", ORIGIN, {"Origin": ORIGIN}),
    ("127.0.0.1", ORIGIN, {**HEADERS, "Origin": "https://example.org"}),
    ("127.0.0.1", "http://example.org", {**HEADERS, "Origin": "http://example.org"}),
    ("192.0.2.1", ORIGIN, HEADERS),
])
def test_rejects_nonlocal_or_unconfirmed_capture(scanner, peer, host, headers):
    app, capture = scanner
    with TestClient(app, base_url=host, client=(peer, 4567)) as client:
        assert client.post("/scanner/capture", headers=headers).status_code == 403
    capture.assert_not_awaited()


def test_local_capture_returns_uncached_grayscale_png(scanner):
    app, capture = scanner
    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 4567)) as client:
        result = client.post("/scanner/capture", headers=HEADERS)
    capture.assert_awaited_once()
    assert result.status_code == 200
    assert result.headers["cache-control"] == "no-store"
    assert result.headers["content-type"] == "image/png"
    with Image.open(BytesIO(result.content)) as image:
        assert image.size == (2, 1)
        assert image.mode == "L"
        assert image.tobytes() == b"\x01\xfe"


@pytest.mark.parametrize("frame", [b"", struct.pack("<II", 5, 5) + b"x", bytes(8)])
def test_incomplete_or_empty_frame_is_rejected(frame):
    with pytest.raises(HTTPException, match="502"):
        futronic._png(frame)


def test_disconnect_terminates_pending_capture(monkeypatch, tmp_path):
    (tmp_path / "ftrScanAPI.dll").touch()
    monkeypatch.setenv("RIDGEVISION_FUTRONIC_DIR", str(tmp_path))
    monkeypatch.setattr(futronic, "PYTHON32", tmp_path / "ftrScanAPI.dll")
    monkeypatch.setattr(futronic, "sys", Mock(platform="win32"))
    process = Mock()
    process.poll.return_value = None
    process.communicate.return_value = (b"", None)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    request = Mock(is_disconnected=AsyncMock(return_value=True))
    with pytest.raises(HTTPException, match="499"):
        asyncio.run(futronic._capture(request))
    process.kill.assert_called_once()
    process.communicate.assert_called_once()


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    dll = tmp_path / "mock.dll"
    dll.write_bytes(b"test")
    api = Mock()
    api.ftrScanOpenDevice.return_value = 10

    def dimensions(device, pointer):
        size = pointer._obj
        size.width, size.height, size.size = 320, 480, 153600
        return True

    api.ftrScanGetImageSize.side_effect = dimensions
    monkeypatch.setattr(futronic_capture, "SDK_SHA256", hashlib.sha256(b"test").hexdigest())
    monkeypatch.setattr(futronic_capture.c, "WinDLL", Mock(return_value=api), raising=False)
    monkeypatch.setattr(futronic_capture.c, "sizeof", lambda _: 4)
    return dll, api


def test_sdk_probe_never_reads_pixels(sdk):
    dll, api = sdk
    assert futronic_capture.run(dll, "probe") == 0
    api.ftrScanIsFingerPresent.assert_not_called()
    api.ftrScanGetFrame.assert_not_called()
    api.ftrScanCloseDevice.assert_called_once_with(10)


def test_fs88h_frame_round_trip(sdk, capsysbinary):
    dll, api = sdk
    pixels = bytes(range(256)) * 600

    def get_frame(device, out, params):
        out.raw = pixels
        return True

    api.ftrScanGetFrame.side_effect = get_frame
    assert futronic_capture.run(dll, "capture") == 0
    raw = capsysbinary.readouterr().out
    with Image.open(BytesIO(futronic._png(raw))) as image:
        assert image.size == (320, 480)
        assert image.tobytes() == pixels
    api.ftrScanCloseDevice.assert_called_once_with(10)


def test_unavailable_reader_returns_no_data(sdk, capsysbinary):
    dll, api = sdk
    api.ftrScanOpenDevice.return_value = None
    assert futronic_capture.run(dll, "capture") == 2
    api.ftrScanGetFrame.assert_not_called()
    assert capsysbinary.readouterr().out == b""
