(() => {
  'use strict';
  const get = id => document.getElementById(id);
  const scanner = get('scanner');
  const feed = get('feed');
  const preview = get('preview');
  const capture = get('capture');
  const analyze = get('analyze');
  const reverse = get('reverse');
  const clarity = get('clarity');
  const paperUpload = get('paper-upload');
  const input = get('file-input');
  const drop = get('drop-zone');
  const list = get('camera-list');
  const error = get('ingest-error');
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
  const intro = get('instructions').textContent;
  let operation = new AbortController();
  let file;
  let source;
  let imageUrl;
  let printPixels;
  let qualityTimer;

  function show(state, title, instructions, status) {
    scanner.dataset.state = state;
    get('scanner-title').textContent = title;
    get('instructions').textContent = instructions;
    get('scanner-status').textContent = status;
    get('sources').hidden = state !== 'idle';
    get('usb-setup').hidden = state !== 'usb-setup';
    get('camera-controls').hidden = state !== 'camera';
    get('review').hidden = state !== 'review';
    reverse.hidden = state !== 'review';
    clarity.hidden = true;
    paperUpload.hidden = state !== 'camera' && !(state === 'review' && source === 'camera');
    get('cancel').hidden = state === 'idle';
    get('sample').hidden = state === 'camera' || state === 'review';
    feed.hidden = state !== 'camera';
    preview.hidden = state !== 'review';
    error.hidden = true;
  }

  function stopCamera() {
    clearInterval(qualityTimer);
    feed.srcObject?.getTracks().forEach(track => track.stop());
    feed.srcObject = null;
    capture.disabled = true;
    get('camera-picker').hidden = true;
    list.replaceChildren();
  }

  // A pending permission prompt can resolve after the user cancels.
  function begin() {
    operation.abort();
    operation = new AbortController();
    stopCamera();
    preview.removeAttribute('src');
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    file = imageUrl = printPixels = null;
    reverse.setAttribute('aria-pressed', 'false');
    reverse.disabled = analyze.disabled = false;
    input.value = '';
    return operation.signal;
  }

  function message(text) {
    error.textContent = text;
    error.hidden = false;
  }

  function reset(reason) {
    begin();
    show('idle', 'Fingerprint scanner', intro, 'Ready to scan');
    if (reason) message(reason);
    get('open-camera').focus({ preventScroll: true });
  }

  const guidance = {
    dark: ['Too dark', 'Use more even light and move shadows off the print.'],
    bright: ['Too bright', 'Move away from glare. Bring the fingerprint closer to fill the square.'],
    contrast: ['Low contrast', 'Try a darker ink impression on plain white paper.'],
    soft: ['Fine lines are hard to see', 'Hold still and adjust the distance until the ridges come into focus.'],
    good: ['Good image detail', 'Check that individual ridge lines are visible.'],
  };

  function checkClarity(frame) {
    const quality = PrintImage.clarity(frame);
    if (clarity.hidden || clarity.dataset.quality !== quality) {
      clarity.dataset.quality = quality;
      const [title, hint] = guidance[quality];
      get('clarity-title').textContent = title;
      get('clarity-hint').textContent = hint;
      clarity.hidden = false;
    }
  }

  function sampleFrame(element, width, height, ctx) {
    const side = Math.min(width, height);
    ctx.drawImage(element, (width - side) / 2, (height - side) / 2, side, side, 0, 0, 256, 256);
    return ctx.getImageData(0, 0, 256, 256);
  }

  function clarityContext() {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 256;
    return canvas.getContext('2d', { willReadFrequently: true });
  }

  async function renderPrint(signal) {
    const canvas = document.createElement('canvas');
    canvas.width = printPixels.width;
    canvas.height = printPixels.height;
    canvas.getContext('2d').putImageData(printPixels, 0, 0);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    if (signal.aborted) return;
    if (!blob) throw new Error('Could not prepare the image.');
    const next = new File([blob], source + '.png', { type: 'image/png' });
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = URL.createObjectURL(next);
    preview.src = imageUrl;
    await preview.decode();
    if (!signal.aborted) file = next;
  }

  reverse.onclick = async () => {
    const { signal } = operation;
    reverse.disabled = analyze.disabled = true;
    try {
      PrintImage.reverse(printPixels);
      await renderPrint(signal);
      if (!signal.aborted) reverse.setAttribute('aria-pressed', reverse.getAttribute('aria-pressed') !== 'true');
    } catch {
      if (!signal.aborted) reset('Could not reverse the image. Try capturing it again.');
    } finally {
      if (!signal.aborted) reverse.disabled = analyze.disabled = false;
    }
  };

  async function review(candidate, method) {
    const signal = begin();
    if (method !== 'camera' && (!candidate?.size || !/^image\/(png|jpeg|bmp|x-ms-bmp|webp)$/i.test(candidate.type))) {
      return reset('Choose a PNG, JPG, BMP or WebP image.');
    }
    show('loading', 'Preparing image', 'Checking your image on this device.', 'Loading');
    source = method;
    let rawUrl;
    try {
      let canvas = candidate;
      if (method !== 'camera') {
        const original = new Image();
        rawUrl = URL.createObjectURL(candidate);
        original.src = rawUrl;
        await original.decode();
        if (signal.aborted) return;
        canvas = document.createElement('canvas');
        const scale = Math.min(1, 2048 / Math.max(original.naturalWidth, original.naturalHeight));
        canvas.width = Math.max(1, Math.round(original.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(original.naturalHeight * scale));
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(original, 0, 0, canvas.width, canvas.height);
      }
      printPixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
      PrintImage.normalize(printPixels);
      await renderPrint(signal);
      if (signal.aborted) return;
      get('retake').textContent = method === 'upload' ? 'Choose another image' : 'Retake';
      show('review', 'Review fingerprint', 'Look for black ridges on white. Reverse the colors if needed. Analyze sends the image shown here.', 'Image ready');
      if (method !== 'usb') checkClarity(sampleFrame(canvas, canvas.width, canvas.height, clarityContext()));
      analyze.focus({ preventScroll: true });
    } catch {
      if (!signal.aborted) reset('Could not read this image. Try a different file or retake the scan.');
    } finally {
      if (rawUrl) URL.revokeObjectURL(rawUrl);
    }
  }

  async function showCameras(track, signal) {
    if (!navigator.mediaDevices.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    if (signal.aborted) return;
    const cameras = devices.filter(item => item.kind === 'videoinput' && item.deviceId);
    if (cameras.length < 2) return;
    cameras.forEach((item, i) => list.add(new Option(item.label || 'Camera ' + (i + 1), item.deviceId)));
    list.value = track.getSettings?.().deviceId || cameras[0].deviceId;
    get('camera-picker').hidden = false;
  }

  async function camera(deviceId) {
    const signal = begin();
    if (!navigator.mediaDevices?.getUserMedia) {
      return reset('Live capture needs HTTPS or localhost and a supported browser. You can also upload a photo.');
    }
    show('camera', 'Camera capture', 'Center one fingerprint in the square. If the ridges stay blurry, upload a clear photo of an ink print on white paper.', 'Opening camera');
    get('cancel').focus({ preventScroll: true });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: { ideal: 1920 }, height: { ideal: 1080 },
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: 'environment' } }),
        },
      });
      if (signal.aborted) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const track = stream.getVideoTracks()[0];
      track.addEventListener('ended', () => reset('Camera disconnected. Reconnect it or upload an image.'), { signal });
      feed.srcObject = stream;
      await feed.play();
      if (signal.aborted) return;
      get('scanner-status').textContent = 'Live camera';
      const ctx = clarityContext();
      const sample = () => {
        if (feed.readyState >= 2 && feed.videoWidth && feed.videoHeight) {
          checkClarity(sampleFrame(feed, feed.videoWidth, feed.videoHeight, ctx));
        }
      };
      sample();
      qualityTimer = setInterval(sample, 500);
      capture.disabled = false;
      capture.focus({ preventScroll: true });
      showCameras(track, signal);
    } catch (err) {
      if (signal.aborted) return;
      const reasons = {
        NotAllowedError: 'Camera access was denied. Allow it in your browser settings or upload an image.',
        NotFoundError: 'No camera found. Connect a camera or upload an image.',
        NotReadableError: 'Camera unavailable. Close other camera apps and try again.',
      };
      reset(reasons[err.name] || 'Could not start the camera. Try again or upload an image.');
    }
  }

  capture.onclick = () => {
    const { videoWidth: w, videoHeight: h } = feed;
    if (!w || !h || feed.readyState < 2) return message('Waiting for the camera. Try again in a moment.');
    capture.disabled = true;
    // Match the centered object-fit: cover square. Never send the surrounding scene.
    const side = Math.min(w, h);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = side;
    canvas.getContext('2d').drawImage(feed, (w - side) / 2, (h - side) / 2, side, side, 0, 0, side, side);
    review(canvas, 'camera');
  };

  function showUsbSetup() {
    show('usb-setup', 'Futronic FS88H', 'USB capture runs on the Windows PC connected to the reader.', 'Local setup');
    get('local-scanner').focus({ preventScroll: true });
  }

  async function usb() {
    const signal = begin();
    if (!local) return showUsbSetup();
    show('usb', 'Futronic FS88H', 'Place one finger flat on the glass and hold still. The reader will capture the image automatically within 20 seconds.', 'Waiting for finger');
    get('cancel').focus({ preventScroll: true });
    try {
      const response = await fetch('/scanner/capture', {
        method: 'POST', headers: { 'X-RidgeVision-Capture': 'FS88H' }, signal, cache: 'no-store',
      });
      if (signal.aborted) return;
      if ([404, 405].includes(response.status) || (response.ok && response.headers.get('content-type') !== 'image/png')) {
        return showUsbSetup();
      }
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || 'Could not start the FS88H. Check the reader and try again.');
      }
      const blob = await response.blob();
      if (!signal.aborted) review(new File([blob], 'fs88h.png', { type: 'image/png' }), 'usb');
    } catch (err) {
      if (!signal.aborted) reset(err instanceof TypeError ? 'Scanner server unavailable. Check the local server or use the camera.' : err.message);
    }
  }

  analyze.onclick = async () => {
    if (!file || analyze.disabled) return;
    analyze.disabled = true;
    error.hidden = true;
    try {
      await window.submitPrediction(file, imageUrl);
    } catch (err) {
      message(err instanceof TypeError ? 'Could not reach the analysis server. Check the connection and try again.' : err.message);
    } finally {
      analyze.disabled = false;
    }
  };

  get('open-camera').onclick = () => camera();
  list.onchange = () => camera(list.value);
  get('open-usb').onclick = usb;
  get('retake').onclick = () => {
    if (source === 'camera') camera();
    else if (source === 'usb') usb();
    else input.click();
  };
  drop.onclick = () => input.click();
  paperUpload.onclick = () => {
    if (scanner.dataset.state === 'camera') reset();
    input.click();
  };
  input.onchange = () => { if (input.files[0]) review(input.files[0], 'upload'); };
  drop.ondragover = event => { event.preventDefault(); drop.classList.add('dragging'); };
  drop.ondragleave = () => drop.classList.remove('dragging');
  drop.ondrop = event => {
    event.preventDefault();
    drop.classList.remove('dragging');
    review(event.dataTransfer.files[0], 'upload');
  };
  get('cancel').onclick = () => reset();
  scanner.addEventListener('reset', () => reset());
  function stopLiveCapture() {
    if (['camera', 'usb'].includes(scanner.dataset.state)) reset();
  }
  window.addEventListener('pagehide', stopLiveCapture);
  document.addEventListener('visibilitychange', () => { if (document.hidden) stopLiveCapture(); });
})();
