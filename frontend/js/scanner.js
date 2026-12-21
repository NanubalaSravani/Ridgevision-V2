(() => {
  'use strict';
  const get = id => document.getElementById(id);
  const scanner = get('scanner');
  const feed = get('feed');
  const preview = get('preview');
  const capture = get('capture');
  const analyze = get('analyze');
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

  function show(state, title, instructions, status) {
    scanner.dataset.state = state;
    get('scanner-title').textContent = title;
    get('instructions').textContent = instructions;
    get('scanner-status').textContent = status;
    get('sources').hidden = state !== 'idle';
    get('usb-setup').hidden = state !== 'usb-setup';
    get('camera-controls').hidden = state !== 'camera';
    get('review').hidden = state !== 'review';
    get('cancel').hidden = state === 'idle';
    get('sample').hidden = state === 'camera' || state === 'review';
    feed.hidden = state !== 'camera';
    preview.hidden = state !== 'review';
    error.hidden = true;
  }

  function stopCamera() {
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
    file = imageUrl = null;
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

  async function review(candidate, method) {
    const signal = begin();
    if (!candidate?.size || !/^image\/(png|jpeg|bmp|x-ms-bmp|webp)$/i.test(candidate.type)) {
      return reset('Choose a PNG, JPG, BMP or WebP image.');
    }
    show('loading', 'Preparing image', 'Checking your image on this device.', 'Loading');
    imageUrl = URL.createObjectURL(candidate);
    preview.src = imageUrl;
    try {
      await preview.decode();
    } catch {
      if (!signal.aborted) reset('Could not read this image. Try a different file or retake the scan.');
      return;
    }
    if (signal.aborted) return;
    file = candidate;
    source = method;
    get('retake').textContent = source === 'upload' ? 'Choose another image' : 'Retake';
    show('review', 'Review fingerprint', 'Check that the ridges are clear. Analyze sends this image to the RidgeVision server for research analysis.', 'Image ready');
    analyze.focus({ preventScroll: true });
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
    show('camera', 'Camera capture', 'Center one fingertip or a printed fingerprint in the square. Use bright, even light and wait for the ridges to come into focus.', 'Opening camera');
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
    const { signal } = operation;
    const { videoWidth: w, videoHeight: h } = feed;
    if (!w || !h || feed.readyState < 2) return message('Waiting for the camera. Try again in a moment.');
    capture.disabled = true;
    // Match the centered object-fit: cover square. Never send the surrounding scene.
    const side = Math.min(w, h);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = side;
    canvas.getContext('2d').drawImage(feed, (w - side) / 2, (h - side) / 2, side, side, 0, 0, side, side);
    stopCamera();
    canvas.toBlob(blob => {
      if (signal.aborted) return;
      if (!blob) return reset('Could not save the frame. Try again.');
      review(new File([blob], 'camera.png', { type: 'image/png' }), 'camera');
    }, 'image/png');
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
