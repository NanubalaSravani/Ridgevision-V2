"""Run with 32-bit CPython. Only 'capture' reads pixels. Nothing is saved to disk."""
import ctypes as c
import hashlib
from pathlib import Path
import struct
import sys
import time

# Pin the verified, signed FS88H x86 DLL instead of loading arbitrary code from Downloads.
SDK_SHA256 = "b33c73596158c907c6843f73755a4d2e7427ad7506c6568cd47adbfe2c2b3b63"


class Size(c.Structure):
    _fields_ = [("width", c.c_int), ("height", c.c_int), ("size", c.c_int)]


def run(path, mode):
    if mode not in ("probe", "capture") or c.sizeof(c.c_void_p) != 4:
        return 1
    if hashlib.sha256(path.read_bytes()).hexdigest() != SDK_SHA256:
        return 5
    api = c.WinDLL(str(path.resolve()), winmode=0x100 | 0x800)
    api.ftrScanOpenDevice.argtypes = []
    api.ftrScanOpenDevice.restype = c.c_void_p
    api.ftrScanCloseDevice.argtypes = [c.c_void_p]
    api.ftrScanCloseDevice.restype = None
    api.ftrScanGetImageSize.argtypes = [c.c_void_p, c.POINTER(Size)]
    api.ftrScanIsFingerPresent.argtypes = [c.c_void_p, c.c_void_p]
    api.ftrScanGetFrame.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]

    device = api.ftrScanOpenDevice()
    if not device:
        return 2
    try:
        size = Size()
        if not api.ftrScanGetImageSize(device, c.byref(size)):
            return 3
        if not (0 < size.width <= 4096 and 0 < size.height <= 4096
                and size.size == size.width * size.height):
            return 3
        if mode == "probe":
            print(f"Futronic ready ({size.width} x {size.height})")
            return 0

        pixels = c.create_string_buffer(size.size)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if api.ftrScanIsFingerPresent(device, None) and api.ftrScanGetFrame(device, pixels, None):
                sys.stdout.buffer.write(struct.pack("<II", size.width, size.height))
                sys.stdout.buffer.write(pixels.raw)
                return 0
            time.sleep(0.15)
        return 4
    finally:
        api.ftrScanCloseDevice(device)


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2]))
