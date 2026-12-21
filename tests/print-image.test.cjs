const test = require('node:test');
const assert = require('node:assert/strict');
const PrintImage = require('../frontend/js/print-image.js');

function sample(pixel) {
  const data = new Uint8ClampedArray(256 * 256 * 4);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const value = pixel(x, y);
      data.set([value, value, value, 255], (256 * y + x) * 4);
    }
  }
  return { width: 256, height: 256, data };
}

test('light-on-dark USB scans and dark-on-light paper prints produce the same black ridges', () => {
  function ink(x, y) {
    return Math.hypot(x - 128, y - 128) < 96 && x % 8 < 4;
  }
  const usb = sample((x, y) => ink(x, y) ? 235 : 15);
  const paper = sample((x, y) => ink(x, y) ? 20 : 240);
  PrintImage.normalize(usb);
  PrintImage.normalize(paper);
  assert.deepEqual(usb.data, paper.data);
  assert.equal(usb.data[0], 255);
  assert.equal(usb.data[(128 * 256 + 128) * 4], 0);
  PrintImage.reverse(usb);
  assert.deepEqual([...usb.data.slice(0, 4)], [0, 0, 0, 255]);
  PrintImage.reverse(usb);
  assert.deepEqual(usb.data, paper.data);
});

test('color scans become neutral grayscale and preserve midtones', () => {
  const print = sample(x => x);
  print.data.set([90, 50, 160, 255], 0);
  PrintImage.normalize(print);
  const [r, g, b, a] = print.data;
  assert.equal(r, g);
  assert.equal(g, b);
  assert.ok(r > 0 && r < 255);
  assert.equal(a, 255);
});

test('camera feedback separates exposure, low contrast, blur and sharp detail', () => {
  assert.equal(PrintImage.clarity(sample(() => 14)), 'dark');
  assert.equal(PrintImage.clarity(sample(() => 252)), 'bright');
  assert.equal(PrintImage.clarity(sample(x => 108 + x % 10)), 'contrast');
  assert.equal(PrintImage.clarity(sample(x => x)), 'soft');
  assert.equal(PrintImage.clarity(sample(x => x > 130 ? 240 : 20)), 'soft');
  assert.equal(PrintImage.clarity(sample(x => 130 + 70 * Math.cos(x / 5))), 'soft');
  assert.equal(PrintImage.clarity(sample(x => x % 10 < 5 ? 45 : 205)), 'good');
});
