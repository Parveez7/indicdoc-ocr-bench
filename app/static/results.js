/** Benchmark tables and charts, drawn from benchmark_summary.json. */
import { attachTip } from "./tip.js";

export const NAMES = {
  tesseract: "Tesseract", easyocr: "EasyOCR", paddleocr: "PaddleOCR", browser: "Tesseract in this browser",
};
const PIPELINES = { none: "None", basic: "Basic", full: "Full", full_no_threshold: "Full, gray" };
const ROWS = {
  printed_english: "Printed English", mixed_indic: "Mixed Indic", invoice: "Invoice", form: "Form",
  receipt: "Receipt", phone_photo: "Phone photo", tilt: "Tilt", perspective: "Perspective", blur: "Blur",
  low_light: "Low light", shadow: "Shadow", low_res: "Low resolution", jpeg: "Heavy JPEG", combined: "Combined",
  "en+hi": "English and Hindi", "en+kn": "English and Kannada",
};
const SOURCES = { slice: "per_slice", degradation: "per_degradation", languages: "per_language" };
const RAMP = ["#ffffff", "#e3effd", "#cce3fd", "#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"];
const $ = (id) => document.getElementById(id);

const ms = (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
const MEASURES = {
  cer: { format: (v) => `${v.toFixed(1)}%`, better: Math.min, limits: [1, 3, 6, 12, 25, 50] },
  wer: { format: (v) => `${v.toFixed(1)}%`, better: Math.min, limits: [2, 5, 10, 20, 40, 70] },
  field_accuracy: { format: (v) => `${v.toFixed(0)}%`, better: Math.max, limits: null },
  latency_median_ms: { format: ms, better: Math.min, limits: null },
};

function element(tag, props = {}, ...children) {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...children);
  return el;
}

function columns(summary) {
  const engines = [...new Set(summary.overall.map((r) => r.engine))];
  const pipelines = Object.keys(PIPELINES).filter((p) => summary.overall.some((r) => r.preprocessing === p));
  return { engines, pipelines };
}

function heading(engines, pipelines, corner) {
  const first = element("tr", {}, element("th", { rowSpan: 2, textContent: corner }));
  for (const engine of engines) {
    const th = element("th", { scope: "colgroup", colSpan: pipelines.length, textContent: NAMES[engine] });
    th.style.setProperty("--engine", `var(--${engine})`);
    first.append(th);
  }
  const second = element("tr");
  for (const _ of engines) second.append(...pipelines.map((p) => element("th", { scope: "col", textContent: PIPELINES[p] })));
  return element("thead", {}, first, second);
}

function drawTable(summary) {
  const { engines, pipelines } = columns(summary);
  const key = $("measure").value;
  const split = $("split").value;
  const { format, better, limits } = MEASURES[key];
  const groups = [["All pages", summary.overall]];
  for (const row of summary[SOURCES[split]]) {
    let group = groups.find((g) => g[2] === row[split]);
    if (!group) groups.push((group = [ROWS[row[split]] ?? row[split], [], row[split]]));
    group[1].push(row);
  }
  const body = element("tbody");
  for (const [name, rows] of groups) {
    const values = rows.map((r) => r[key]).filter((v) => v != null);
    if (!values.length) continue;
    const best = better(...values);
    const n = key === "field_accuracy" ? `n = ${rows[0].n_fields} fields` : `n = ${rows[0].n}`;
    const tr = element("tr", {}, element("th", { scope: "row" }, `${name} `, element("small", { textContent: n })));
    for (const engine of engines) {
      for (const pipeline of pipelines) {
        const row = rows.find((r) => r.engine === engine && r.preprocessing === pipeline);
        const td = element("td", { textContent: row?.[key] == null ? "" : format(row[key]) });
        if (row?.[key] != null) {
          if (limits) {
            const step = limits.filter((limit) => row[key] >= limit).length;
            td.style.background = RAMP[step];
            if (step >= 5) td.style.color = "white";
          }
          if (format(row[key]) === format(best)) td.classList.add("best");
          attachTip(td, [
            `${NAMES[engine]}, clean-up: ${PIPELINES[pipeline].toLowerCase()}`,
            `CER ${row.cer}% (95% interval ${row.cer_low} to ${row.cer_high})`,
            `WER ${row.wer}%`,
            `Median ${ms(row.latency_median_ms)}, 95th percentile ${ms(row.latency_p95_ms)}`,
          ].join("\n"));
        }
        tr.append(td);
      }
    }
    body.append(tr);
  }
  $("table").replaceChildren(element("table", { className: "data" }, heading(engines, pipelines, "Best in each row is outlined"), body));
}

function drawEffects(summary) {
  const { engines, pipelines } = columns(summary);
  const treated = pipelines.filter((p) => p !== "none");
  const words = { helps: "Helps", hurts: "Hurts", unclear: "Unclear" };
  const signed = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v).toFixed(1)}`;
  const body = element("tbody");
  const groups = [["All pages", summary.preprocessing_effect]];
  for (const slice of new Set(summary.per_slice.map((r) => r.slice))) {
    groups.push([ROWS[slice], summary.preprocessing_effect_per_slice.filter((r) => r.slice === slice)]);
  }
  for (const [name, rows] of groups) {
    const n = element("small", { textContent: `n = ${rows[0]?.n}` });
    const tr = element("tr", {}, element("th", { scope: "row" }, `${name} `, n));
    for (const engine of engines) {
      for (const pipeline of treated) {
        const row = rows.find((r) => r.engine === engine && r.preprocessing === pipeline);
        const td = element("td");
        if (row) {
          const tag = element("span", { className: "tag", textContent: `${words[row.verdict]} ` });
          td.append(tag, signed(row.cer_change), element("small", { textContent: `${signed(row.low)} to ${signed(row.high)}` }));
          if (row.verdict === "helps") td.style.background = "#d5e7fd";
          if (row.verdict === "hurts") td.style.background = "#fbd9d6";
        }
        tr.append(td);
      }
    }
    body.append(tr);
  }
  $("effects").replaceChildren(element("table", { className: "data" }, heading(engines, treated, ""), body));
}

const NS = "http://www.w3.org/2000/svg";
function svg(tag, attributes = {}, text) {
  const el = document.createElementNS(NS, tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
  if (text != null) el.textContent = text;
  return el;
}

const SHAPES = {
  none: "M-7,0a7,7 0 1,0 14,0a7,7 0 1,0 -14,0",
  basic: "M-6.5,-6.5h13v13h-13z",
  full: "M0,-8L8,6.5H-8z",
  full_no_threshold: "M0,-8.5L8.5,0L0,8.5L-8.5,0z",
};

function drawScatter(summary) {
  const { engines, pipelines } = columns(summary);
  const points = summary.overall.filter((r) => pipelines.includes(r.preprocessing));
  const wide = $("scatter").clientWidth > 600;
  const [width, height] = wide ? [960, 420] : [420, 400];
  const pad = { left: 52, right: 20, top: 12, bottom: 48 };
  const times = points.map((p) => p.latency_median_ms);
  const [low, high] = [Math.log(Math.min(...times) / 1.25), Math.log(Math.max(...times) * 1.25)];
  const top = Math.ceil((Math.max(...points.map((p) => p.cer)) * 1.08) / 5) * 5;
  const x = (v) => pad.left + ((Math.log(v) - low) / (high - low)) * (width - pad.left - pad.right);
  const y = (v) => height - pad.bottom - (v / top) * (height - pad.top - pad.bottom);
  const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Character error rate against median time per page" });
  for (let v = 0; v <= top; v += top > 30 ? 10 : 5) {
    chart.append(svg("line", { class: "grid", x1: pad.left, x2: width - pad.right, y1: y(v), y2: y(v) }));
    chart.append(svg("text", { x: pad.left - 8, y: y(v) + 5, "text-anchor": "end" }, `${v}%`));
  }
  const ticks = wide ? [100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000] : [200, 500, 1000, 2000, 5000, 10000];
  for (const v of ticks.filter((t) => Math.log(t) > low && Math.log(t) < high)) {
    chart.append(svg("line", { class: "grid", x1: x(v), x2: x(v), y1: pad.top, y2: height - pad.bottom }));
    chart.append(svg("text", { x: x(v), y: height - pad.bottom + 20, "text-anchor": "middle" }, ms(v).replace(".0", "")));
  }
  chart.append(svg("text", { x: (pad.left + width - pad.right) / 2, y: height - 6, "text-anchor": "middle" }, "Median time per page, log scale"));
  const front = points.filter((p) => summary.pareto_front.includes(`${p.engine}/${p.preprocessing}`))
    .sort((a, b) => a.latency_median_ms - b.latency_median_ms);
  if (front.length > 1) chart.append(svg("polyline", { class: "front", points: front.map((p) => `${x(p.latency_median_ms)},${y(p.cer)}`).join(" ") }));
  for (const p of points) {
    const mark = svg("path", {
      class: "mark", d: SHAPES[p.preprocessing], fill: `var(--${p.engine})`, tabindex: 0, role: "img",
      transform: `translate(${x(p.latency_median_ms)} ${y(p.cer)})`,
      "aria-label": `${NAMES[p.engine]}, clean-up ${PIPELINES[p.preprocessing]}: CER ${p.cer}%, ${ms(p.latency_median_ms)}`,
    });
    attachTip(mark, `${NAMES[p.engine]}, clean-up: ${PIPELINES[p.preprocessing].toLowerCase()}\nCER ${p.cer}%\nMedian ${ms(p.latency_median_ms)}`);
    chart.append(mark);
  }
  const swatch = (shape, fill, text) => {
    const icon = svg("svg", { viewBox: "-10 -10 20 20", "aria-hidden": "true" });
    icon.append(svg("path", { d: SHAPES[shape], fill }));
    return element("span", {}, icon, text);
  };
  const legend = element("div", { className: "legend" },
    ...engines.map((e) => swatch("none", `var(--${e})`, NAMES[e])),
    ...pipelines.map((p) => swatch(p, "var(--ink-soft)", `Clean-up: ${PIPELINES[p].toLowerCase()}`)));
  if (front.length > 1) {
    const line = svg("svg", { viewBox: "-10 -10 20 20", "aria-hidden": "true" });
    line.append(svg("line", { x1: -10, x2: 10, y1: 0, y2: 0, stroke: "var(--ink-soft)", "stroke-width": 2, "stroke-dasharray": "5 3" }));
    legend.append(element("span", {}, line, "Best trade-offs"));
  }
  $("scatter").replaceChildren(legend, chart);
}

function writeCopy(summary) {
  const { engines } = columns(summary);
  const names = new Intl.ListFormat("en").format(engines.map((e) => NAMES[e]));
  const { images, seed, version } = summary.dataset;
  const machine = summary.engines[engines[0]].machine;
  $("intro-text").textContent = `${names}, tested on ${images} synthetic pages in English, Hindi and Kannada. Pick a page and compare what each engine reads, with and without image clean-up.`;
  const best = summary.overall.reduce((a, b) => (b.cer < a.cer ? b : a));
  const label = (r) => `${NAMES[r.engine]} ${r.preprocessing === "none" ? "without clean-up" : `with ${PIPELINES[r.preprocessing].toLowerCase()} clean-up`}`;
  const lead = [`${label(best)} had the lowest error rate: ${best.cer}% of characters wrong, at a median ${ms(best.latency_median_ms)} per page.`];
  const close = summary.closest_rival;
  if (close) {
    lead.push(`${label(close.rival)} came next with ${close.rival.cer}% at ${ms(close.rival.latency_median_ms)}.`);
    if (!close.separable) lead.push("The gap between these two is too small to call on this many pages, so speed and language should decide.");
  }
  $("results-lead").textContent = lead.join(" ");
  const paragraphs = [
    `The test set has ${images} pages generated by code (version ${version}, seed ${seed}), so the exact text of every page is known. It covers notices, invoices, forms, receipts, pages that mix English with Hindi or Kannada, and 48 simulated phone photos.`,
    "Character error rate is the number of single-character edits needed to turn the engine's output into the true text, divided by the length of the true text. Rates pool all pages in a group, so long pages count for more. Text is compared after Unicode NFC normalisation, with punctuation kept.",
    "All engines run with their default settings. Boxes from every engine go through the same reading-order step, so the comparison is about recognition and not about output order.",
    `Times were measured on ${machine.logical_cores} CPU cores (${machine.cpu}), without a GPU. Model loading is excluded. Your machine will give different times.`,
    "Generated pages are cleaner and more regular than real ones. Treat these numbers as a comparison between engines, not as a forecast for your own documents.",
  ];
  $("method-text").replaceChildren(...paragraphs.map((text) => element("p", { textContent: text })));
}

export function renderResults(summary) {
  writeCopy(summary);
  drawTable(summary);
  drawEffects(summary);
  drawScatter(summary);
  $("measure").addEventListener("change", () => drawTable(summary));
  $("split").addEventListener("change", () => drawTable(summary));
  let last = $("scatter").clientWidth;
  addEventListener("resize", () => {
    if ($("scatter").clientWidth === last) return;
    last = $("scatter").clientWidth;
    drawScatter(summary);
  });
}
