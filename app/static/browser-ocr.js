/** OCR inside the visitor's browser with Tesseract compiled to WebAssembly.
 *  Used on static hosting, where the Python engines cannot run. Files come from
 *  vendor/, which `npm run build` fills from npm packages. */

export const BROWSER_ENGINE = "browser";
const PACKS = { en: "eng", hi: "hin", kn: "kan" };
const root = new URL("vendor/", document.baseURI).href;
const workers = new Map();
let report = () => {};

async function loadWorker(languages) {
  const packs = languages.map((code) => PACKS[code]);
  const key = packs.join("+");
  if (!workers.has(key)) {
    const ready = import(`${root}tesseract.esm.min.js`).then(({ default: Tesseract }) =>
      Tesseract.createWorker(packs, 1, {
        workerPath: `${root}worker.min.js`,
        corePath: `${root}core`,
        langPath: `${root}lang`,
        logger: ({ status, progress }) => {
          if (status === "recognizing text") report(`Reading the page: ${Math.round(100 * progress)}%`);
          else report("Loading Tesseract and its language models.");
        },
      }));
    workers.set(key, ready);
    ready.catch(() => workers.delete(key)); // let the next click try again
  }
  return workers.get(key);
}

export async function readInBrowser(image, languages, onProgress) {
  report = onProgress;
  let worker;
  try {
    worker = await loadWorker(languages);
  } catch {
    throw new Error("Tesseract could not be loaded. Check your connection, then try again.");
  }
  await image.decode();
  const canvas = Object.assign(document.createElement("canvas"), { width: image.naturalWidth, height: image.naturalHeight });
  canvas.getContext("2d").drawImage(image, 0, 0);
  const start = performance.now();
  const { data } = await worker.recognize(canvas, {}, { blocks: true, text: false });
  const latency = performance.now() - start;
  const lines = (data.blocks ?? [])
    .flatMap((block) => block.paragraphs)
    .flatMap((paragraph) => paragraph.lines)
    .map((line) => line.words.filter((word) => word.text.trim()))
    .filter((words) => words.length);
  return {
    engine: BROWSER_ENGINE,
    text: lines.map((words) => words.map((w) => w.text).join(" ")).join("\n"),
    boxes: lines.flat().map(({ text, confidence, bbox: b }) => ({
      text,
      confidence: confidence / 100,
      polygon: [[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]],
    })),
    fields: {},
    latency_ms: latency,
    image: { width: canvas.width, height: canvas.height },
  };
}
