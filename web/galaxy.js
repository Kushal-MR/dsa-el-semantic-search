/* Draw the projected notes and handle map pan, zoom, and selection. */
"use strict";

class Galaxy {
  constructor(canvas, legend, info, select) {
    this.canvas = canvas;
    this.legend = legend;
    this.info = info;
    this.select = select;
    this.ctx = canvas.getContext("2d");
    this.points = new Map();
    this.colours = new Map();
    this.reset();
    this.results = new Set();
    this.related = new Set();
    this.trace = [];
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      this.zoomBy(Math.exp(-event.deltaY * 0.002), this.pointer(event));
    }, { passive: false });
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0 || this.drag) return;
      canvas.setPointerCapture(event.pointerId);
      this.drag = { id: event.pointerId, start: this.pointer(event), x: this.x, y: this.y, moved: false };
    });
    canvas.addEventListener("pointermove", event => {
      const pointer = this.pointer(event);
      if (this.drag?.id === event.pointerId) {
        const dx = pointer.x - this.drag.start.x, dy = pointer.y - this.drag.start.y;
        this.drag.moved ||= Math.hypot(dx, dy) > 4;
        if (this.drag.moved) {
          this.x = this.drag.x + dx;
          this.y = this.drag.y + dy;
          this.draw();
        }
      } else {
        this.describe(this.hit(pointer));
      }
    });
    canvas.addEventListener("pointerup", event => {
      if (this.drag?.id !== event.pointerId) return;
      if (!this.drag.moved) {
        const point = this.hit(this.pointer(event));
        this.describe(point);
        if (point) this.select(point);
      }
      this.drag = null;
    });
    canvas.addEventListener("pointercancel", () => { this.drag = null; });
    canvas.addEventListener("lostpointercapture", () => { this.drag = null; });
    canvas.addEventListener("pointerleave", () => this.describe());
  }

  setPoints(rows, fresh = []) {
    const palette = ["#177463", "#c0611d", "#7057a8", "#2f6fbf", "#b8406f", "#6d8a1f", "#8a6a12", "#2a8a9a"];
    this.points = new Map(rows.map(row => [row.id, row]));
    const subjects = [...new Set(rows.map(row => row.subject))].sort();
    this.colours = new Map(subjects.map((subject, i) =>
      [subject, palette[i] || "hsl(" + ((i * 137.508) % 360) + " 52% 36%)"]));
    this.legend.replaceChildren(...subjects.map(subject => {
      const item = document.createElement("li");
      item.textContent = subject;
      item.style.setProperty("--dot", this.colours.get(subject));
      return item;
    }));
    this.describe();
    this.flash(fresh);
  }

  /* Newly inserted chunks pulse for a few seconds so live updates are visible. */
  flash(ids) {
    this.fresh = new Set(ids);
    this.freshStart = performance.now();
    cancelAnimationFrame(this.flashFrame);
    const tick = () => {
      this.draw();
      if (this.fresh.size && performance.now() - this.freshStart < 6000) {
        this.flashFrame = requestAnimationFrame(tick);
      } else {
        this.fresh = new Set();
        this.draw();
      }
    };
    tick();
  }

  describe(point) {
    this.info.textContent = point ? point.subject + " · " + point.file + " · " + locationLabel(point)
      : this.points.size.toLocaleString("en-IN") + " chunks · hover a dot to see its file, click to open it · drag to pan, scroll to zoom";
  }

  reset() {
    this.x = this.y = 0;
    this.zoom = 1;
    if (this.results) this.draw();
  }

  zoomBy(factor, anchor) {
    const { width, height } = this.canvas.getBoundingClientRect();
    const { x, y } = anchor || { x: width / 2, y: height / 2 };
    const zoom = Math.max(0.5, Math.min(12, this.zoom * factor));
    this.x = x - (x - this.x) * zoom / this.zoom;
    this.y = y - (y - this.y) * zoom / this.zoom;
    this.zoom = zoom;
    this.draw();
  }

  pointer(event) {
    const rect = this.canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }

  position(point, width, height) {
    const pad = 19;
    return [this.x + (pad + point.x * Math.max(1, width - 2 * pad)) * this.zoom,
            this.y + (pad + point.y * Math.max(1, height - 2 * pad)) * this.zoom];
  }

  hit(pointer) {
    const { width, height } = this.canvas.getBoundingClientRect();
    let nearest, radius = 11;
    for (const point of this.points.values()) {
      const [x, y] = this.position(point, width, height);
      const distance = Math.hypot(x - pointer.x, y - pointer.y);
      if (distance < radius) {
        nearest = point;
        radius = distance;
      }
    }
    return nearest;
  }

  showSearch(results, trace) {
    this.results = new Set(results.map(row => row.id));
    this.trace = trace;
    this.related.clear();
    this.draw();
  }

  draw() {
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1, ctx = this.ctx;
    if (this.canvas.width !== Math.round(width * ratio) ||
        this.canvas.height !== Math.round(height * ratio)) {
      this.canvas.width = Math.round(width * ratio);
      this.canvas.height = Math.round(height * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const visited = new Set(), edges = new Set();
    ctx.strokeStyle = "rgba(20, 65, 58, .06)";
    ctx.beginPath();
    for (const step of this.trace) {
      const target = this.points.get(step.node_id), source = this.points.get(step.from_id);
      if (!target) continue;
      visited.add(step.node_id);
      const key = Math.min(step.from_id, step.node_id) + ":" + Math.max(step.from_id, step.node_id);
      if (source && !edges.has(key)) {
        edges.add(key);
        ctx.moveTo(...this.position(source, width, height));
        ctx.lineTo(...this.position(target, width, height));
      }
    }
    ctx.stroke();
    for (const point of this.points.values()) {
      const [x, y] = this.position(point, width, height);
      const related = this.related.has(point.id), result = this.results.has(point.id);
      if (visited.has(point.id) || result || related) {
        ctx.beginPath();
        ctx.arc(x, y, result || related ? 10 : 8, 0, 2 * Math.PI);
        ctx.strokeStyle = related ? "#b66b10" : result ? "#184eab" : "rgba(20, 65, 58, .25)";
        ctx.lineWidth = result || related ? 2 : 1;
        ctx.stroke();
      }
      if (this.fresh?.has(point.id)) {
        const phase = ((performance.now() - this.freshStart) % 1200) / 1200;
        ctx.beginPath();
        ctx.arc(x, y, 6 + phase * 16, 0, 2 * Math.PI);
        ctx.strokeStyle = "rgba(214, 120, 20, " + (1 - phase) + ")";
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, result || related ? 5 : 4, 0, 2 * Math.PI);
      ctx.fillStyle = this.colours.get(point.subject);
      ctx.fill();
    }
  }
}
