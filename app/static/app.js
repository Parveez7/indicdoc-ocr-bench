/** Demo workbench. Works with the FastAPI backend, or without one using recorded results. */
import { NAMES, renderResults } from "./results.js";
import { attachTip } from "./tip.js";
import { BROWSER_ENGINE, readInBrowser } from "./browser-ocr.js";

const $ = (id) => document.getElementById(id);
const config = window.INDICDOC ?? {};
const base = (config.apiBase ?? "").replace(/\/$/, "");
const PIPELINE_HELP = {
  none: "None",
  basic: "Basic: gray, 2x larger, more contrast",
  full: "Full: denoise, straighten, contrast, black and white",
  full_no_threshold: "Full, but kept in gray",
};
const MAX_BYTES = 10 * 1024 * 1024;

const state = { live: false, health: null, samples: [], page: null, engine: "tesseract", token: 0 };

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok || !(response.headers.get("content-type") ?? "").includes("json")) throw new Error(url);
  return response.json();
}

async function start() {
  try {
    if (!config.staticOnly) {
      state.health = await getJson(`${base}/health`);
      state.live = true;
    }
  } catch {
    state.live = false;
  }
  const imageRoot = state.live ? `${base}/sample-images/` : "data/samples/";
  const [samples, summary] = await Promise.allSettled([
    getJson(state.live ? `${base}/samples` : "data/samples/samples.json"),
    getJson(state.live ? `${base}/benchmark/summary` : "data/benchmark_summary.json"),
  ]);
  if (samples.status === "fulfilled") {
    state.samples = samples.value.map((s) => ({ ...s, url: imageRoot + s.image }));
  }
  document.querySelectorAll("[data-github]").forEach((link) => {
    if (config.githubUrl) Object.assign(link, { href: config.githubUrl, hidden: false });
  });
  buildControls();
  buildSamples();
  if (summary.status === "fulfilled") renderResults(summary.value);
  else $("results-lead").textContent = "No results yet. Run python scripts/run_benchmark.py, then reload this page.";
  if (state.samples.length) selectPage(state.samples[0]);
  else setStatus("No sample pages found. Upload an image to begin.");
}

/* Controls */

function engineList() {
  if (state.live) {
    return Object.entries(state.health.engines).map(([id, e]) => ({ id, enabled: e.available, reason: e.reason }));
  }
  const recorded = new Set(state.samples.flatMap((s) => s.results.map((r) => r.engine)));
  const upload = state.page?.upload;
  const list = Object.keys(NAMES).filter((id) => recorded.has(id)).map((id) => ({
    id, enabled: !upload, reason: "new images need the Python backend",
  }));
  return [...list, { id: BROWSER_ENGINE, enabled: true }];
}

function buildControls() {
  const engines = engineList();
  if (!engines.find((e) => e.id === state.engine && e.enabled)) {
    state.engine = engines.find((e) => e.enabled)?.id ?? state.engine;
  }
  $("engines").replaceChildren(...engines.map(({ id, enabled }) => {
    const label = document.createElement("label");
    label.className = "engine";
    const input = Object.assign(document.createElement("input"), {
      type: "radio", name: "engine", value: id, checked: id === state.engine, disabled: !enabled,
    });
    input.addEventListener("change", () => { state.engine = id; refresh(); });
    const text = document.createElement("span");
    text.textContent = NAMES[id] ?? id;
    label.append(input, text);
    return label;
  }));
  const off = engines.filter((e) => !e.enabled);
  const reasons = [...new Set(off.map((e) => e.reason))];
  $("engine-hint").textContent = reasons
    .map((r) => `${new Intl.ListFormat("en").format(off.filter((e) => e.reason === r).map((e) => NAMES[e.id] ?? e.id))}: ${r}.`)
    .join(" ");
  const select = $("preprocessing");
  if (!select.options.length) {
    select.append(...Object.entries(PIPELINE_HELP).map(([value, text]) => new Option(text, value)));
    select.addEventListener("change", refresh);
    $("languages").addEventListener("change", refresh);
    $("controls").addEventListener("submit", (event) => { event.preventDefault(); run(); });
  }
}

function buildSamples() {
  const items = state.samples.map((sample) => {
    const button = Object.assign(document.createElement("button"), { type: "button", title: sample.title });
    button.setAttribute("aria-pressed", "false");
    button.append(Object.assign(new Image(), { src: sample.url, alt: sample.title }));
    button.addEventListener("click", () => selectPage(sample));
    sample.button = button;
    return button;
  });
  const drop = document.createElement("label");
  drop.className = "drop";
  drop.innerHTML = "<span>Use your own image</span><small>PNG, JPG or WebP up to 10 MB</small>";
  const input = Object.assign(document.createElement("input"), { type: "file", accept: "image/png,image/jpeg,image/webp" });
  input.addEventListener("change", () => { if (input.files[0]) selectUpload(input.files[0]); input.value = ""; });
  drop.append(input);
  $("samples").replaceChildren(...[...items, drop].map((el) => {
    const li = document.createElement("li");
    li.append(el);
    return li;
  }));
  // Accept a dropped file anywhere on the demo, since people rarely aim at the small tile.
  const area = $("bench");
  area.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  area.addEventListener("dragleave", () => drop.classList.remove("over"));
  area.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    if (e.dataTransfer.files[0]) selectUpload(e.dataTransfer.files[0]);
  });
}

/* Choosing a page */

function selectPage(page) {
  state.page = page;
  state.samples.forEach((s) => s.button.setAttribute("aria-pressed", String(s === page)));
  $("image").src = page.url;
  $("image").alt = page.title;
  $("page-title").textContent = page.title;
  if (page.languages) $("languages").value = page.languages.join(",");
  $("languages").disabled = !page.upload;
  buildControls();
  refresh();
}

function selectUpload(file) {
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    return setStatus(`${file.name} is not a PNG, JPG or WebP image.`, true);
  }
  if (file.size > MAX_BYTES) return setStatus(`${file.name} is larger than 10 MB. Choose a smaller file.`, true);
  if (state.uploadUrl) URL.revokeObjectURL(state.uploadUrl);
  state.uploadUrl = URL.createObjectURL(file);
  selectPage({ upload: true, file, title: file.name, url: state.uploadUrl, results: [] });
}

/** Show the recorded result for the current choice, or invite the reader to run it. */
function refresh() {
  state.token += 1; // results still on their way belong to an older choice
  $("run").disabled = false;
  const page = state.page;
  if (!page) return;
  const browser = state.engine === BROWSER_ENGINE;
  $("preprocessing").disabled = browser;
  if (browser) $("preprocessing").value = "none";
  const recorded = page.results.find(
    (r) => r.engine === state.engine && r.preprocessing === $("preprocessing").value,
  );
  $("run").hidden = !state.live && !browser;
  $("run").textContent = browser ? "Read it in this browser" : recorded ? "Read it again now" : "Read this page";
  if (recorded) {
    show({ ...recorded, image: { width: page.width, height: page.height } });
    setStatus("Showing the output recorded during the benchmark.");
  } else {
    clear();
    setStatus(browser ? "The first run downloads the language model, about 4 MB." : "");
  }
}

async function run() {
  const page = state.page;
  if (!page) return;
  const token = ++state.token;
  const languages = $("languages").value;
  $("run").disabled = true;
  setStatus(`${NAMES[state.engine] ?? state.engine} is reading the page.`);
  try {
    let result;
    if (state.engine === BROWSER_ENGINE) {
      result = await readInBrowser($("image"), languages.split(","), (text) => token === state.token && setStatus(text));
    } else {
      const body = new FormData();
      const file = page.file ?? (await (await fetch(page.url)).blob());
      body.append("image", file, page.file?.name ?? page.image);
      body.append("engine", state.engine);
      body.append("preprocessing", $("preprocessing").value);
      body.append("languages", languages);
      if (page.doc_type) body.append("document_type", Object.keys(page.fields).length ? page.doc_type : "none");
      const response = await fetch(`${base}/ocr`, { method: "POST", body });
      result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "The page could not be read.");
    }
    if (token !== state.token) return;
    show(result);
    setStatus(["Read just now.", result.image.note].filter(Boolean).join(" "));
  } catch (error) {
    if (token === state.token) {
      const offline = error instanceof TypeError;
      setStatus(offline ? "The server did not answer. Check that it is running, then try again." : error.message, true);
    }
  } finally {
    if (token === state.token) $("run").disabled = false;
  }
}

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

/* Showing a result */

const normalise = (text) => text.normalize("NFC").split(/\s+/).filter(Boolean);

function editTable(a, b) {
  const rows = Array.from({ length: a.length + 1 }, (_, i) => {
    const row = new Uint32Array(b.length + 1);
    row[0] = i;
    return row;
  });
  for (let j = 1; j <= b.length; j++) rows[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      rows[i][j] = Math.min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
  }
  return rows;
}

function characterErrorRate(truth, text) {
  const a = [...normalise(truth).join(" ")];
  const b = [...normalise(text).join(" ")];
  return (100 * editTable(a, b)[a.length][b.length]) / a.length;
}

/** For each word read, say whether it is right, and collect the words missed before it. */
function compareWords(truth, words) {
  const a = normalise(truth);
  const table = editTable(a, words);
  const marks = words.map(() => ({ ok: true, expected: null, missed: [] }));
  const tail = [];
  let i = a.length;
  let j = words.length;
  while (i || j) {
    const same = i && j && a[i - 1] === words[j - 1];
    if (i && j && table[i][j] === table[i - 1][j - 1] + (same ? 0 : 1)) {
      if (!same) Object.assign(marks[j - 1], { ok: false, expected: a[i - 1] });
      i--; j--;
    } else if (j && table[i][j] === table[i][j - 1] + 1) {
      marks[--j].ok = false;
    } else {
      (j < words.length ? marks[j].missed : tail).unshift(a[--i]);
    }
  }
  return { marks, tail };
}

function show(result) {
  const truth = state.page.text;
  const image = result.image;
  const svg = $("overlay");
  svg.setAttribute("viewBox", `0 0 ${image.width} ${image.height}`);
  const reference = truth ? ` ${normalise(truth).join(" ")} ` : null;
  svg.replaceChildren(...result.boxes.map((box) => {
    const shape = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    shape.setAttribute("points", box.polygon.map((p) => p.join(",")).join(" "));
    if (reference && !reference.includes(` ${normalise(box.text).join(" ")} `)) shape.classList.add("wrong");
    const sure = box.confidence == null ? "no confidence given" : `${Math.round(100 * box.confidence)}% confident`;
    attachTip(shape, `${box.text}\n${sure}`);
    return shape;
  }));
  $("box-note").textContent = !result.boxes.length
    ? "The engine found no text on this page."
    : truth
      ? "Solid boxes match the true text. Dashed red boxes contain a mistake."
      : "Hover over a box to see its text and confidence.";

  const known = result.boxes.map((b) => b.confidence).filter((c) => c != null);
  const confidence = known.length ? `${Math.round((100 * known.reduce((x, y) => x + y, 0)) / known.length)}%` : "none";
  const figures = [
    ...(truth ? [["Characters wrong", `${characterErrorRate(truth, result.text).toFixed(1)}%`]] : []),
    ["Time", `${Math.round(result.latency_ms).toLocaleString("en-IN")} ms`],
    ["Mean confidence", confidence],
  ];
  $("figures").replaceChildren(...figures.map(([name, value]) => {
    const group = document.createElement("div");
    group.append(
      Object.assign(document.createElement("dt"), { textContent: name }),
      Object.assign(document.createElement("dd"), { textContent: value }),
    );
    return group;
  }));
  showText(result.text, truth);
  showFields(result.fields ?? {}, state.page.fields ?? {}, result.engine);
}

function showText(text, truth) {
  const lines = text.split("\n").map(normalise);
  const comparison = truth ? compareWords(truth, lines.flat()) : null;
  let index = 0;
  const missed = (words) => Object.assign(document.createElement("del"), { textContent: `${words.join(" ")} ` });
  const paragraphs = lines.map((words) => {
    const p = document.createElement("p");
    for (const word of words) {
      const mark = comparison?.marks[index++];
      if (mark?.missed.length) p.append(missed(mark.missed));
      if (mark && !mark.ok) {
        const el = Object.assign(document.createElement("mark"), { textContent: word });
        attachTip(el, mark.expected ? `Should be: ${mark.expected}` : "Not on the page");
        p.append(el, " ");
      } else {
        p.append(`${word} `);
      }
    }
    return p;
  });
  if (comparison?.tail.length) paragraphs.at(-1).append(missed(comparison.tail));
  $("reading").replaceChildren(...paragraphs);
  $("reading-note").textContent = truth
    ? "Red words are misread. Struck-out words are on the page but were missed."
    : "";
}

const FIELD_NAMES = {
  seller_name: "Seller", invoice_number: "Invoice number", date: "Date", tax_amount: "Tax", total_amount: "Total",
  name: "Name", date_of_birth: "Date of birth", phone: "Phone", city: "City", pincode: "PIN code",
  total: "Total", item_count: "Number of items",
};
const AMOUNTS = new Set(["tax_amount", "total_amount", "total"]);
const fieldKey = (name, value) => {
  if (value == null) return null;
  if (AMOUNTS.has(name)) return Number(value.replace(/[^\d.]/g, "")).toFixed(2);
  return value.replace(/\s+/g, ["name", "city", "seller_name"].includes(name) ? " " : "").trim().toLowerCase();
};

function showFields(fields, truth, engine) {
  const names = Object.keys(fields);
  if (!names.length) {
    const p = document.createElement("p");
    p.textContent = engine === BROWSER_ENGINE
      ? "The field rules are part of the Python backend, so they do not run in the browser."
      : "Fields are extracted from invoices, forms and receipts. This page is none of these.";
    return $("fields").replaceChildren(p);
  }
  const table = document.createElement("table");
  const body = table.createTBody();
  for (const name of names) {
    const row = body.insertRow();
    row.append(Object.assign(document.createElement("th"), { scope: "row", textContent: FIELD_NAMES[name] ?? name }));
    const cell = row.insertCell();
    cell.textContent = fields[name].value ?? "Not found";
    if (name in truth && fieldKey(name, fields[name].value) !== fieldKey(name, truth[name])) {
      cell.classList.add("bad");
      cell.append(Object.assign(document.createElement("small"), { textContent: `Should be ${truth[name]}` }));
    }
  }
  $("fields").replaceChildren(table);
}

function clear() {
  $("overlay").replaceChildren();
  $("figures").replaceChildren();
  $("fields").replaceChildren();
  $("box-note").textContent = "";
  $("reading-note").textContent = "";
  const p = document.createElement("p");
  p.textContent = "Nothing read yet. Choose an engine, then read the page.";
  $("reading").replaceChildren(p);
}

start();
