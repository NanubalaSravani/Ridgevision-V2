// Work entirely on the device, before the user chooses to submit an image.
const PrintImage = (() => {
  'use strict';

  function luminance(data, offset) {
    return (77 * data[offset] + 150 * data[offset + 1] + 29 * data[offset + 2] + 128) >> 8;
  }

  function percentile(histogram, count, fraction) {
    let remaining = count * fraction;
    for (let i = 0; i < histogram.length; i++) {
      remaining -= histogram[i];
      if (remaining <= 0) return i;
    }
    return 255;
  }

  function normalize({ data, width, height }) {
    const levels = new Uint32Array(256);
    const border = new Uint32Array(256);
    const margin = Math.max(1, Math.round(Math.min(width, height) * 0.06));
    let borderCount = 0;
    for (let y = 0, i = 0; y < height; y++) {
      for (let x = 0; x < width; x++, i += 4) {
        const gray = luminance(data, i);
        data[i] = gray;
        levels[gray]++;
        if (x < margin || x >= width - margin || y < margin || y >= height - margin) {
          border[gray]++;
          borderCount++;
        }
      }
    }
    // Use the surrounding paper or empty platen to choose polarity. Limit the
    // contrast stretch so a blank or noisy frame cannot become a high-contrast print.
    const low = percentile(levels, width * height, 0.02);
    const high = percentile(levels, width * height, 0.98);
    const background = percentile(border, borderCount, 0.5);
    const negative = background < (high - low < 20 ? 128 : (low + high) / 2);
    const white = negative ? 255 - low : high;
    const gain = 255 / Math.max(85, high - low);
    for (let i = 0; i < data.length; i += 4) {
      const value = negative ? 255 - data[i] : data[i];
      data[i] = data[i + 1] = data[i + 2] = 255 - (white - value) * gain;
    }
  }

  function reverse({ data }) {
    for (let i = 0; i < data.length; i += 4) {
      data[i] = data[i + 1] = data[i + 2] = 255 - data[i];
    }
  }

  // Estimate visibility on the unprocessed center crop. These are guidance
  // thresholds for a 256 px sample, not a fingerprint detector or identity check.
  function clarity({ data, width, height }) {
    const gray = new Uint8Array(width * height);
    const histogram = new Uint32Array(256);
    for (let i = 0; i < gray.length; i++) {
      gray[i] = luminance(data, 4 * i);
      histogram[gray[i]]++;
    }
    const low = percentile(histogram, gray.length, 0.05);
    const high = percentile(histogram, gray.length, 0.95);
    if (high < 60) return 'dark';
    if (low > 235) return 'bright';
    if (high - low < 32) return 'contrast';

    // Require detail in multiple areas so one sharp page edge is insufficient.
    let detailed = 0;
    let blocks = 0;
    for (let y = 1; y + 16 < height; y += 16) {
      for (let x = 1; x + 16 < width; x += 16) {
        let edges = 0;
        let curvature = 0;
        for (let row = y; row < y + 16; row++) {
          for (let col = x; col < x + 16; col++) {
            const i = row * width + col;
            const dx = gray[i + 1] - gray[i - 1];
            const dy = gray[i + width] - gray[i - width];
            if (Math.abs(dx) + Math.abs(dy) > 35) edges++;
            curvature += Math.abs(4 * gray[i] - gray[i - 1] - gray[i + 1]
              - gray[i - width] - gray[i + width]);
          }
        }
        if (edges >= 45 && curvature > 256 * 7) detailed++;
        blocks++;
      }
    }
    return detailed >= blocks * 0.12 ? 'good' : 'soft';
  }

  return { normalize, reverse, clarity };
})();

if (typeof module !== 'undefined') module.exports = PrintImage;
