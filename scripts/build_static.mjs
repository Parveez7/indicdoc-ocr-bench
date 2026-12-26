// Build the static demo into public/. It needs no server: sample pages show recorded
// results, and uploads are read by Tesseract compiled to WebAssembly.
import { appendFileSync, cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "public");
const modules = join(root, "node_modules");

const copies = [
  ["app/static", "."],
  ["data/samples", "data/samples"],
  ["results/benchmark_summary.json", "data/benchmark_summary.json"],
  ["node_modules/tesseract.js/dist/tesseract.esm.min.js", "vendor/tesseract.esm.min.js"],
  ["node_modules/tesseract.js/dist/worker.min.js", "vendor/worker.min.js"],
  // The worker picks the variant that this browser supports.
  ...["lstm", "simd-lstm", "relaxedsimd-lstm"].map((kind) => [
    `node_modules/tesseract.js-core/tesseract-core-${kind}.wasm.js`,
    `vendor/core/tesseract-core-${kind}.wasm.js`,
  ]),
  ...["eng", "hin", "kan"].map((pack) => [
    `node_modules/@tesseract.js-data/${pack}/4.0.0_best_int/${pack}.traineddata.gz`,
    `vendor/lang/${pack}.traineddata.gz`,
  ]),
];

if (!existsSync(modules)) throw new Error("Run npm install first.");
rmSync(out, { recursive: true, force: true });
for (const [from, to] of copies) {
  const source = join(root, from);
  if (!existsSync(source)) throw new Error(`Missing ${from}. Run the benchmark and scripts/build_samples.py first.`);
  mkdirSync(dirname(join(out, to)), { recursive: true });
  cpSync(source, join(out, to), { recursive: true });
}
// A deployed page only looks for a backend when config.js names one.
appendFileSync(join(out, "config.js"), "window.INDICDOC.staticOnly = !window.INDICDOC.apiBase;\n");
console.log(`Static demo written to ${out}`);
