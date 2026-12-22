// The leaf classifier for the demo page: the Keras network re-written in plain JavaScript.
// test_classifier.py runs this file and Keras on the same pictures and fails if they disagree.

// Resize like cv2.resize (bilinear, no smoothing, rounded to whole pixel values) and scale to 0-1.
// rgba: the picture's pixels as the canvas gives them; returns size x size x 3 in RGB order.
function prepare(rgba, width, height, size) {
  const out = new Float32Array(size * size * 3);
  const axis = (d, length) => {
    let s = (d + 0.5) * length / size - 0.5, a = Math.floor(s), f = s - a;
    if (a < 0) { a = 0; f = 0; }
    if (a >= length - 1) { a = length - 1; f = 0; }
    return [a, Math.min(a + 1, length - 1), f];
  };
  for (let y = 0; y < size; y++) {
    const [y0, y1, fy] = axis(y, height);
    for (let x = 0; x < size; x++) {
      const [x0, x1, fx] = axis(x, width);
      for (let c = 0; c < 3; c++) {
        const at = (px, py) => rgba[(py * width + px) * 4 + c];
        const top = at(x0, y0) * (1 - fx) + at(x1, y0) * fx;
        const bottom = at(x0, y1) * (1 - fx) + at(x1, y1) * fx;
        out[(y * size + x) * 3 + c] = Math.round(top * (1 - fy) + bottom * fy) / 255;
      }
    }
  }
  return out;
}

// 3x3 convolution with zero padding, then ReLU. Arrays are row, column, channel, as in Keras.
function conv(input, size, inChannels, { kernel, bias }) {
  const outChannels = bias.length;
  const out = new Float32Array(size * size * outChannels);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const o = (y * size + x) * outChannels;
      out.set(bias, o);
      for (let i = 0; i < 3; i++) {
        const yy = y + i - 1;
        if (yy < 0 || yy >= size) continue;
        for (let j = 0; j < 3; j++) {
          const xx = x + j - 1;
          if (xx < 0 || xx >= size) continue;
          for (let c = 0; c < inChannels; c++) {
            const value = input[(yy * size + xx) * inChannels + c];
            const k = ((i * 3 + j) * inChannels + c) * outChannels;
            for (let n = 0; n < outChannels; n++) out[o + n] += value * kernel[k + n];
          }
        }
      }
      for (let n = 0; n < outChannels; n++) if (out[o + n] < 0) out[o + n] = 0;
    }
  }
  return out;
}

function pool(input, size, channels, p) {
  const next = Math.floor(size / p);
  const out = new Float32Array(next * next * channels);
  for (let y = 0; y < next; y++) {
    for (let x = 0; x < next; x++) {
      for (let c = 0; c < channels; c++) {
        let max = -Infinity;
        for (let i = 0; i < p; i++) {
          for (let j = 0; j < p; j++) max = Math.max(max, input[((y * p + i) * size + x * p + j) * channels + c]);
        }
        out[(y * next + x) * channels + c] = max;
      }
    }
  }
  return out;
}

function dense(input, { kernel, bias }) {
  const out = Float32Array.from(bias);
  for (let i = 0; i < input.length; i++) {
    for (let n = 0; n < out.length; n++) out[n] += input[i] * kernel[i * out.length + n];
  }
  return out;
}

// spec: model.json; buffer: weights.bin (every Keras weight as float32, in the order Keras lists them).
function load(spec, buffer) {
  let offset = 0;
  const take = (length) => new Float32Array(buffer, (offset += length * 4) - length * 4, length);
  let size = spec.size, channels = 3;
  const convs = spec.conv.map(([filters, p]) => {
    const layer = { filters, p, size, channels, kernel: take(9 * channels * filters), bias: take(filters) };
    size = Math.floor(size / p);
    channels = filters;
    return layer;
  });
  const hidden = { kernel: take(size * size * channels * spec.hidden), bias: take(spec.hidden) };
  const last = { kernel: take(spec.hidden * spec.classes.length), bias: take(spec.classes.length) };
  if (offset !== buffer.byteLength) throw new Error('weights.bin does not fit model.json');
  return { spec, convs, hidden, last };
}

// -> one probability per class in spec.classes
function predict(net, image) {
  let x = image;
  for (const layer of net.convs) x = pool(conv(x, layer.size, layer.channels, layer), layer.size, layer.filters, layer.p);
  x = dense(x, net.hidden).map((v) => Math.max(v, 0));
  const scores = dense(x, net.last);
  const top = Math.max(...scores);
  const exp = Array.from(scores, (v) => Math.exp(v - top));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map((v) => v / sum);
}

// Index of the disease the model names, or null for "not sure": it must pick a disease, not "Other", with
// at least spec.threshold confidence.
function decide(spec, probabilities) {
  const best = probabilities.indexOf(Math.max(...probabilities));
  return best === spec.other || probabilities[best] < spec.threshold ? null : best;
}

if (typeof module !== 'undefined') module.exports = { prepare, load, predict, decide };
