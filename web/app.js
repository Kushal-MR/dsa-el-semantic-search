/* Connect the local search API to result cards and an animated canvas replay. */
"use strict";

const byId = (id) => document.getElementById(id);
const eventKinds = {
  TRACE_ENTRY: "entry", TRACE_VISIT: "visit", TRACE_ACCEPT: "accept",
  TRACE_HOP: "hop", TRACE_DROP_LAYER: "drop", TRACE_RESULT: "result",
};
const styles = getComputedStyle(document.documentElement);
const colour = (kind) => styles.getPropertyValue("--" + kind).trim();

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const message = Array.isArray(data.detail) ? data.detail[0]?.msg : data.detail;
    throw new Error(message || "The local server could not complete the request.");
  }
  return data;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function locationLabel(note) {
  const format = note.format || "pdf";
  const label = format === "pdf" ? "Page" : format === "pptx" ? "Slide" : "Chunk";
  return label + " " + (note.location ?? note.page);
}

function noteLink(result, label) {
  const format = result.format || "pdf";
  const download = format === "docx" || format === "pptx";
  const link = element("a", label || (format === "pdf" ? "Open at page" : download ? "Download" : "Open note"));
  const params = new URLSearchParams({ file: result.file });
  if (format === "pdf") {
    const page = result.location ?? result.page;
    params.set("page", page);
    link.href = "/pdf?" + params + "#page=" + encodeURIComponent(page);
  } else {
    link.href = "/note?" + params;
  }
  if (download) link.download = "";
  else {
    link.target = "_blank";
    link.rel = "noopener";
  }
  return link;
}

function resultCard(result) {
  const card = element("article", "", "result-card");
  const header = element("div", "", "result-heading");
  header.append(element("span", result.subject, "subject"), element("h3", result.file),
                element("span", locationLabel(result), "page"));
  if (typeof result.dist === "number") {
    // Cosine distance 0 = same meaning, 1 = unrelated. Show it as a match percentage.
    const match = Math.max(0, Math.min(100, Math.round((1 - result.dist) * 100)));
    const badge = element("span", match + "% match", "match");
    badge.style.setProperty("--match", match + "%");
    header.append(badge);
  }
  const actions = element("div", "", "actions");
  const button = element("button", "Related", "secondary");
  button.type = "button";
  button.setAttribute("aria-expanded", "false");
  const related = element("div", "", "related");
  related.hidden = true;
  let links = null;
  button.addEventListener("click", async () => {
    related.hidden = !related.hidden;
    button.setAttribute("aria-expanded", String(!related.hidden));
    if (related.hidden) {
      if (relatedOwner === result.id) showRelated(null, []);
      return;
    }
    if (links) {
      showRelated(result.id, links);
      return;
    }
    related.textContent = "Loading related pages…";
    button.disabled = true;
    try {
      const { neighbours } = await request("/neighbours?id=" + result.id);
      const list = element("ul");
      for (const note of neighbours) {
        const item = element("li");
        item.append(noteLink(note, note.subject + " · " + note.file + " · " + locationLabel(note)));
        list.append(item);
      }
      related.replaceChildren(neighbours.length ? list : element("p", "No related pages."));
      links = neighbours;
      showRelated(result.id, links);
    } catch (error) {
      related.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
  actions.append(noteLink(result), button);
  card.append(header);
  if (result.section) card.append(element("p", result.section, "note-section"));
  card.append(element("p", result.snippet, "snippet"), actions, related);
  return card;
}

class Replay {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.play = byId("play");
    this.step = byId("step");
    this.status = byId("replay-status");
    this.speed = byId("speed");
    this.play.addEventListener("click", () => this.toggle());
    this.step.addEventListener("click", () => {
      this.pause();
      if (this.cursor === this.trace.length) this.restart();
      this.advance(1);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
    this.load([], false);
  }

  load(trace, truncated) {
    this.pause();
    this.trace = trace;
    this.truncated = truncated;
    this.top = trace[0]?.layer ?? 0;
    this.play.disabled = !trace.length;
    this.step.disabled = !trace.length;
    this.restart();
    this.update();
  }

  restart() {
    this.cursor = 0;
    this.nodes = new Map();
    this.edges = new Map();
    this.drops = new Map();
  }

  pause() {
    cancelAnimationFrame(this.frame);
    this.frame = null;
    this.play.textContent = "Play";
  }

  toggle() {
    if (this.frame != null) {
      this.pause();
      return;
    }
    if (this.cursor === this.trace.length) this.restart();
    this.play.textContent = "Pause";
    let last = performance.now(), credit = 0;
    const tick = (now) => {
      credit += Math.min(now - last, 150) * Number(this.speed.value) / 1000;
      last = now;
      if (credit >= 1) {
        const steps = Math.floor(credit);
        credit -= steps;
        this.advance(steps);
      }
      if (this.cursor === this.trace.length) this.pause();
      else this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  mark(layer, id, kind) {
    const key = layer + ":" + id;
    const previous = this.nodes.get(key);
    if (!previous || (kind && kind !== "visit" && previous.kind !== "result")) {
      this.nodes.set(key, { layer, id, kind: kind || "visit" });
    }
  }

  advance(count) {
    const end = Math.min(this.trace.length, this.cursor + count);
    while (this.cursor < end) {
      const row = this.trace[this.cursor++];
      const kind = eventKinds[row.event];
      this.mark(row.layer, row.node_id, kind);
      if (row.from_id >= 0) {
        this.mark(row.layer, row.from_id);
        const key = row.layer + ":" + row.from_id + ">" + row.node_id;
        if (!this.edges.has(key) || kind !== "visit") {
          this.edges.set(key, { layer: row.layer, source: row.from_id, target: row.node_id, kind });
        }
      } else if (kind === "drop") {
        this.mark(row.layer + 1, row.node_id);
        this.drops.set(row.layer + ":" + row.node_id, row);
      }
    }
    this.update();
  }

  update() {
    this.draw();
    updateRace(this.cursor, this.trace.length);
    if (!this.trace.length) {
      this.status.textContent = "Search to start a replay.";
      return;
    }
    const event = this.trace[this.cursor - 1];
    const suffix = this.truncated ? " · trace capped" : "";
    this.status.textContent = (event ? eventKinds[event.event] + " · Layer " + event.layer + " · " : "")
      + this.cursor + " / " + this.trace.length + " steps" + suffix;
  }

  point(layer, id, width, band) {
    const { x, y } = galaxy.points.get(id) || { x: 0.5, y: 0.5 };
    return [58 + x * Math.max(1, width - 72), (this.top - layer + 0.18 + 0.64 * y) * band];
  }

  draw() {
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1, ctx = this.context;
    if (this.canvas.width !== Math.round(width * ratio) ||
        this.canvas.height !== Math.round(height * ratio)) {
      this.canvas.width = Math.round(width * ratio);
      this.canvas.height = Math.round(height * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const band = height / (this.top + 1);
    ctx.font = "11px Segoe UI, sans-serif";
    for (let i = 0; i <= this.top; i++) {
      ctx.fillStyle = i % 2 ? "#edf2ed" : "#f8faf7";
      ctx.fillRect(0, i * band, width, band);
      ctx.fillStyle = "#52635c";
      ctx.fillText("Layer " + (this.top - i), 8, i * band + Math.min(17, band - 2));
    }
    const line = (from, to, kind, dashed = false) => {
      ctx.beginPath();
      ctx.setLineDash(dashed ? [4, 4] : []);
      ctx.strokeStyle = colour(kind);
      ctx.globalAlpha = dashed || kind === "hop" ? 0.85 : 0.38;
      ctx.lineWidth = dashed || kind === "hop" ? 2 : 1;
      ctx.moveTo(...from);
      ctx.lineTo(...to);
      ctx.stroke();
    };
    for (const edge of this.edges.values()) {
      line(this.point(edge.layer, edge.source, width, band),
           this.point(edge.layer, edge.target, width, band), edge.kind);
    }
    for (const row of this.drops.values()) {
      line(this.point(row.layer + 1, row.node_id, width, band),
           this.point(row.layer, row.node_id, width, band), "drop", true);
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    for (const node of this.nodes.values()) {
      ctx.beginPath();
      ctx.fillStyle = colour(node.kind);
      ctx.arc(...this.point(node.layer, node.id, width, band),
              node.kind === "result" ? 6 : node.kind === "visit" ? 3 : 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

let raceData = null, evaluationPrefix = [], relatedOwner = null;
const galaxy = new Galaxy(byId("galaxy"), byId("subjects"), byId("galaxy-info"), openPoint);
const replay = new Replay(byId("graph"));
const searchError = byId("search-error");
const reindex = byId("reindex");
let galaxySelection = 0;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

async function loadGalaxy(highlightNew = false) {
  try {
    const before = new Set(galaxy.points.keys());
    const rows = await request("/galaxy");
    galaxy.setPoints(rows, highlightNew ? rows.filter(row => !before.has(row.id)).map(row => row.id) : []);
    replay.draw();
  } catch (error) {
    galaxy.setPoints([]);
    byId("galaxy-info").textContent = error.message;
  }
}

async function openPoint(point) {
  const selected = ++galaxySelection;
  const container = byId("galaxy-selection");
  try {
    const { chunk } = await request("/neighbours?id=" + point.id);
    if (selected === galaxySelection) container.replaceChildren(resultCard(chunk));
  } catch (error) {
    if (selected === galaxySelection) container.textContent = error.message;
  }
}

function showRelated(owner, notes) {
  relatedOwner = owner;
  galaxy.related = new Set(notes.map(row => row.id));
  galaxy.draw();
}

function setRace(data) {
  raceData = data;
  byId("race").hidden = !data;
  evaluationPrefix = [0];
  if (!data) return;
  for (const row of data.trace) {
    evaluationPrefix.push(evaluationPrefix.at(-1) +
      (row.event === "TRACE_ENTRY" || row.event === "TRACE_VISIT" ? 1 : 0));
  }
  byId("race-hnsw-time").textContent = data.hnsw.time_ms.toFixed(3) + " ms";
  byId("race-brute-time").textContent = data.brute_force.time_ms.toFixed(3) + " ms";
  byId("p-checked").textContent = fmt(data.hnsw.distance_computations);
  byId("p-checked-sub").textContent = "of " + fmt(data.chunks_total)
    + " chunks compared for the last question; brute force compares all of them";
}

function updateRace(cursor, length) {
  if (!raceData) return;
  const done = cursor === length;
  const { chunks_total: total, hnsw, brute_force: brute, recall } = raceData;
  const graphCount = done ? hnsw.distance_computations : evaluationPrefix[cursor];
  const bruteCount = done ? brute.distance_computations
    : Math.floor(brute.distance_computations * cursor / length);
  const meter = (key, current, end) => {
    byId("race-" + key).textContent = fmt(current) + " / " + fmt(end);
    const bar = byId("race-" + key + "-meter");
    bar.max = Math.max(1, end);
    bar.value = current;
  };
  meter("hnsw", graphCount, Math.max(total, hnsw.distance_computations));
  meter("brute", bruteCount, brute.distance_computations);
  if (!done) {
    byId("race-summary").textContent = "";
    return;
  }
  const share = total ? 100 * hnsw.distance_computations / total : 0;
  const speed = hnsw.time_ms > 0 ? brute.time_ms / hnsw.time_ms : 0;
  const same = Math.round(recall * raceData.hnsw.results.length);
  byId("race-summary").replaceChildren(
    element("strong", "HNSW compared the question with " + fmt(hnsw.distance_computations)
      + " of " + fmt(total) + " chunks (" + share.toFixed(1) + "%)"),
    element("span", " and returned " + same + " of the same " + raceData.hnsw.results.length
      + " answers as brute force" + (speed >= 1.05 ? ", " + speed.toFixed(1) + "× faster." : ".")));
}

const fmt = (n) => Number(n).toLocaleString("en-IN");

byId("zoom-in").addEventListener("click", () => galaxy.zoomBy(1.3));
byId("zoom-out").addEventListener("click", () => galaxy.zoomBy(1 / 1.3));
byId("reset-map").addEventListener("click", () => galaxy.reset());
byId("race-replay").addEventListener("click", () => {
  replay.pause();
  replay.restart();
  replay.update();
  if (reduceMotion.matches) replay.advance(replay.trace.length);
  else replay.toggle();
});

let lastRevision = null, statusTimer = null;

function ago(seconds) {
  if (seconds < 60) return Math.max(1, Math.round(seconds)) + " s ago";
  if (seconds < 3600) return Math.round(seconds / 60) + " min ago";
  return Math.round(seconds / 3600) + " h ago";
}

const activityText = {
  added: ["+", "inserted into the graph"], changed: ["~", "re-indexed after an edit"],
  removed: ["−", "tombstoned"], compacted: ["⟲", "graph compacted"],
  rebuilt: ["⟲", "full rebuild"], error: ["!", "could not be read"],
};

function renderStatus(info) {
  byId("p-files").textContent = fmt(info.files_total || 0);
  byId("p-files-sub").textContent = (info.subjects || []).length
    ? "files · " + info.subjects.join(", ") : "files";
  byId("p-chunks").textContent = fmt(info.chunks_total || 0);
  const layers = info.layers || [];
  byId("p-layers").textContent = layers.length || "–";
  byId("p-layers-sub").textContent = layers.length ? "layers · " + layers.map((n, i) =>
    "L" + i + ": " + fmt(n)).reverse().join(" · ") : "layers";
  byId("l-tombstones").textContent = fmt(info.tombstones || 0);

  const pill = byId("live-pill");
  pill.hidden = !info.watching;
  pill.classList.toggle("busy", !!info.updating);
  const last = (info.activity || [])[0];
  byId("live-text").textContent = info.updating ? "Updating index…"
    : "Watching notes folder" + (last ? " · last change " + ago(Date.now() / 1000 - last.time) : "");

  const list = byId("activity");
  const rows = (info.activity || []).map(event => {
    const [icon, verb] = activityText[event.kind] || ["•", event.kind];
    const item = element("li", "", "activity-row " + event.kind);
    const what = event.kind === "error" ? event.detail : (event.chunks + " chunk"
      + (event.chunks === 1 ? "" : "s") + " " + verb + " · " + event.seconds + " s");
    item.append(element("span", icon, "icon"), element("span", event.file, "file"),
                element("span", what, "what"),
                element("span", ago(Date.now() / 1000 - event.time), "when"));
    return item;
  });
  list.replaceChildren(...(rows.length ? rows : [element("li",
    info.watching ? "No changes yet. Add a PDF to the notes folder and watch it appear."
      : "Live updates start after the first full index.", "empty-row")]));
}

async function showIndexStatus() {
  clearTimeout(statusTimer);
  try {
    const info = await request("/status");
    reindex.disabled = info.status === "running";
    byId("index-status").textContent = info.error || (info.status === "running" ? info.phase
      : info.search_error || "");
    renderStatus(info);
    if (lastRevision !== null && info.revision !== lastRevision) {
      const kind = info.activity?.[0]?.kind;
      if (kind === "rebuilt" || kind === "compacted" || info.status === "ready") {
        // Chunk IDs were renumbered, so old results and traces no longer apply.
        setRace(null);
        replay.load([], false);
        galaxy.showSearch([], []);
        relatedOwner = null;
        galaxySelection++;
        byId("galaxy-selection").replaceChildren();
        byId("search-stats").textContent = "";
        byId("results").replaceChildren(element("p", "The index was rebuilt. Search again.", "empty"));
      }
      await loadGalaxy(true);
    }
    lastRevision = info.revision;
    statusTimer = setTimeout(showIndexStatus, info.status === "running" || info.updating ? 750 : 3000);
  } catch (error) {
    reindex.disabled = false;
    byId("index-status").textContent = error.message;
    statusTimer = setTimeout(showIndexStatus, 5000);
  }
}

async function loadScale() {
  try {
    const rows = await request("/benchmarks");
    byId("scale-rows").replaceChildren(...rows.map(row => {
      const tr = element("tr");
      tr.append(element("td", fmt(row.n)), element("td", row.brute_ms.toFixed(1) + " ms"),
                element("td", row.hnsw_ms.toFixed(2) + " ms"),
                element("td", Math.round(row.brute_ms / row.hnsw_ms) + "×", "faster"),
                element("td", (100 * row.recall).toFixed(1) + "%"));
      return tr;
    }));
  } catch (error) {
    byId("scale-rows").replaceChildren(element("tr", "", ""));
  }
}

const EXAMPLES = [
  "how does round robin scheduling work", "what is a threaded binary tree",
  "circular queue overflow condition", "what is quantum entanglement", "deadlock prevention",
];
byId("examples").append(...EXAMPLES.map(text => {
  const chip = element("button", text, "chip");
  chip.type = "button";
  chip.addEventListener("click", () => {
    byId("question").value = text;
    byId("search-form").requestSubmit();
  });
  return chip;
}));

reindex.addEventListener("click", async () => {
  reindex.disabled = true;
  try {
    await request("/reindex", { method: "POST" });
    await showIndexStatus();
  } catch (error) {
    byId("index-status").textContent = error.message;
    reindex.disabled = false;
  }
});

byId("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = byId("question").value.trim();
  if (!query) {
    searchError.textContent = "Enter a search question.";
    searchError.hidden = false;
    return;
  }
  const button = byId("search-button");
  if (button.disabled) return;
  searchError.hidden = true;
  button.disabled = true;
  button.textContent = "Searching…";
  const post = (url) => request(url, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, ef_search: Number(byId("ef").value) }),
  });
  try {
    // Every search also runs brute force, so the comparison is always on screen.
    let data, racing = true;
    try {
      data = await post("/race");
    } catch (error) {
      racing = false;
      data = await post("/search");
    }
    const results = racing ? data.hnsw.results : data.results;
    const total = racing ? data.chunks_total : data.stats.chunks_total;
    const checks = racing ? data.hnsw.distance_computations : data.stats.distance_computations;
    byId("search-stats").textContent = "compared with " + fmt(checks) + " of " + fmt(total) + " chunks";
    byId("results").replaceChildren(...(results.length
      ? results.map(resultCard) : [element("p", "No matching notes.", "empty")]));
    setRace(racing ? data : null);
    relatedOwner = null;
    galaxySelection++;
    byId("galaxy-selection").replaceChildren();
    galaxy.showSearch(results, data.trace);
    replay.load(data.trace, data.trace_truncated);
    // Pace the replay so any search plays back in about six seconds.
    byId("speed").value = Math.max(5, Math.min(600, Math.round(data.trace.length / 6)));
    if (data.trace.length) {
      if (reduceMotion.matches) replay.advance(data.trace.length);
      else replay.toggle();
    }
  } catch (error) {
    searchError.textContent = error.message;
    searchError.hidden = false;
  } finally {
    button.textContent = "Search";
    button.disabled = false;
  }
});

showIndexStatus();
loadGalaxy();
loadScale();
