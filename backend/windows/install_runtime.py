"""Install an isolated 32-bit runtime for ScanAPI without changing system Python."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-win32.zip"
SHA256 = "daf24de7fb3b173e94e56a201d3f38dfedebbdc7ed1925f7aeb8ed588e2b4189"

if __name__ == "__main__":
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    if sha256(archive).hexdigest() != SHA256:
        raise SystemExit("Unexpected Python runtime download. Installation cancelled.")
    with ZipFile(BytesIO(archive)) as package:
        package.extractall(Path(__file__).resolve().parents[2] / ".scanner-runtime")
