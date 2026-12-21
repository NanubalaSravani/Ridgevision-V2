# RidgeVision scanner

On this Windows PC, run `start-ridgevision.cmd` in the project root. The launcher prefers the project's virtual environment. To start manually, use Python 3.11 with the dependencies in `backend/requirements.txt`.

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [the scanner](http://127.0.0.1:8000/). The page requests camera access only after **Open camera**. Center a clear print in the square. The camera stops on capture, cancellation or leaving the page. Camera snapshots, USB scans and file uploads all go through a local preview. **Analyze fingerprint** sends the selected image to the configured prediction server. Use **Cancel** or **Reset Scanner** to discard it.

Camera photos differ from contact scans. The model is experimental and has no validation for determining a person's blood type from these captures. Phone unlock and laptop sign-in readers use [device-local verification](https://www.w3.org/TR/webauthn-2/#sctn-authenticator-biometrics) and do not provide fingerprint images to the website.

## Image clarity and colors

The camera checks exposure, contrast and fine detail twice a second on the device. These hints cannot verify that an image contains a fingerprint. If the lines remain unclear, select **Upload a fingerprint on paper** and choose a well-lit, closely cropped photo of a single ink impression on white paper.

The review screen converts each image to grayscale, estimates the background from its edges and adjusts contrast for dark ridges on white. Use **Reverse colors** if the estimate is wrong. Analysis receives the same PNG shown in the preview. File uploads larger than 2048 pixels on their longest side are scaled down to keep processing practical on phones.

Run `node tests/print-image.test.cjs` from the project root to check the image processing and clarity hints with synthetic patterns.

## Futronic FS88H on Windows

1. Connect the reader, install the [Futronic USB driver](https://www.futronic-tech.com/download.php) if needed, and close other applications using the reader.
2. Keep the supplied x86 ScanAPI 13.12.5231.2079 package in `%USERPROFILE%\Downloads\ftrScanApiEx_v4.5\ftrScanApiEx_v4.5`. For another folder, set `$env:RIDGEVISION_FUTRONIC_DIR` to the directory with `ftrScanAPI.dll` in the terminal used for both setup and the server.
3. Run `.\setup-scanner.cmd` from the project root. It downloads the hash-checked [embeddable 32-bit Python runtime](https://www.python.org/downloads/release/python-3119/) into `.scanner-runtime` on first use. The helper checks the DLL against the supplied signed build. The setup probe opens the reader to check its image dimensions without capturing a print.
4. Start the local server as above. Click **Use USB scanner** and hold one finger still on the glass. The scan times out after 20 seconds. The local helper passes grayscale pixels through a pipe. The local API returns a PNG with caching disabled.

The hosted site also shows **Use USB scanner**. It displays setup instructions and a link to the local scanner. Opening the link does not start a scan. Select **Use USB scanner** again on the local page to begin.

The USB endpoint requires a same-origin request on loopback. It only accesses the reader on the Windows PC serving the page. Keep the service on loopback. The project excludes the runtime from Git and deployments. The vendor DLL remains outside the repository.

## Static hosting and mobile

Publish `frontend/` over HTTPS for [live camera access](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia). A phone opening a plain HTTP LAN address cannot use live capture. When hosting separately, set `window.RIDGEVISION_API_URL` in `config.js` to the HTTPS prediction endpoint and allow the site's origin on the API. Camera and file capture work independently of the Windows SDK.

The scanner uses local CSS. Rebuild the report's generated utilities if its Tailwind classes change, from the repository root.

```sh
npx --yes tailwindcss@3.4.17 -c frontend/tailwind.config.cjs -o frontend/styles/utilities.css --minify
```
