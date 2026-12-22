// Used by test_classifier.py: runs the page's network on pictures given as JSON on stdin
// ([{rgba: base64 RGBA pixels, width, height}]) and prints the probabilities and the decision for each.
const fs = require('fs');
const { prepare, load, predict, decide } = require('./docs/predict.js');
const spec = JSON.parse(fs.readFileSync('docs/model.json', 'utf8'));
const bytes = fs.readFileSync('docs/weights.bin');
const net = load(spec, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const pictures = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(pictures.map((p) => {
  const probabilities = predict(net, prepare(Buffer.from(p.rgba, 'base64'), p.width, p.height, spec.size));
  return { probabilities, decision: decide(spec, probabilities) };
})));
