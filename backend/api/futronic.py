"""Local, one-shot FS88H capture. The browser must approve analysis separately."""
import asyncio
from io import BytesIO
import os
from pathlib import Path
import struct
import subprocess
import sys

from fastapi import APIRouter, HTTPException, Request, Response
from PIL import Image

router = APIRouter()
HELPER = Path(__file__).resolve().parents[1] / "windows" / "futronic_capture.py"
PYTHON32 = HELPER.parents[2] / ".scanner-runtime" / "python.exe"
DEFAULT_SDK = Path.home() / "Downloads" / "ftrScanApiEx_v4.5" / "ftrScanApiEx_v4.5"
BUSY = asyncio.Lock()
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
ERRORS = {
    1: "Could not load the 32-bit Futronic SDK. Run setup-scanner.cmd again.",
    2: "Connect the FS88H, check its USB driver and close other scanner apps.",
    3: "The FS88H could not report its image size. Reconnect it and try again.",
    4: "No clear scan in 20 seconds. Place your finger flat and try again.",
    5: "This website requires the Futronic ScanAPI 13.12.5231.2079 DLL.",
}


def _png(frame: bytes) -> bytes:
    if len(frame) < 8:
        raise HTTPException(502, "Incomplete scanner response.")
    width, height = struct.unpack_from("<II", frame)
    if not (0 < width <= 4096 and 0 < height <= 4096 and len(frame) == 8 + width * height):
        raise HTTPException(502, "Invalid scanner image dimensions.")
    output = BytesIO()
    Image.frombytes("L", (width, height), frame[8:]).save(output, "PNG")
    return output.getvalue()


async def _capture(request: Request) -> bytes:
    dll = Path(os.getenv("RIDGEVISION_FUTRONIC_DIR", DEFAULT_SDK)) / "ftrScanAPI.dll"
    if sys.platform != "win32" or not PYTHON32.is_file() or not dll.is_file():
        raise HTTPException(503, "Run setup-scanner.cmd on the Windows PC with the Futronic SDK.")
    try:
        process = subprocess.Popen(
            [str(PYTHON32), "-I", str(HELPER), str(dll.resolve()), "capture"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except OSError as exc:
        raise HTTPException(503, "Could not start the scanner helper. Run setup-scanner.cmd again.") from exc

    # Drain stdout while checking for a cancelled browser request, including on Windows
    # event loops without asyncio subprocess support.
    read = asyncio.create_task(asyncio.to_thread(process.communicate))
    deadline = asyncio.get_running_loop().time() + 25
    try:
        while not read.done():
            if await request.is_disconnected():
                raise HTTPException(499, "Scan cancelled.")
            if asyncio.get_running_loop().time() >= deadline:
                raise HTTPException(504, ERRORS[4])
            await asyncio.wait([read], timeout=0.2)
        frame, _ = read.result()
        if process.returncode:
            raise HTTPException(504 if process.returncode == 4 else 503,
                                ERRORS.get(process.returncode, "The scanner stopped unexpectedly."))
        return _png(frame)
    finally:
        if process.poll() is None:
            process.kill()
        await read


@router.post("/scanner/capture")
async def capture(request: Request) -> Response:
    # Other API routes allow cross-origin requests. Never expose this PC's reader to them.
    if (not request.client or request.client.host not in LOOPBACK
            or request.url.hostname not in LOOPBACK
            or request.headers.get("origin") != f"{request.url.scheme}://{request.url.netloc}"
            or request.headers.get("x-ridgevision-capture") != "FS88H"):
        raise HTTPException(403, "Open RidgeVision on localhost on the PC connected to the reader.")
    if BUSY.locked():
        raise HTTPException(409, "The scanner is busy. Try again in a moment.")
    async with BUSY:
        return Response(await _capture(request), media_type="image/png", headers={"Cache-Control": "no-store"})
