"use strict";

const state = { offset: 0, limit: 12, total: 0, lastEvent: 0, selected: null };

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (res.status === 204) return null;
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}

async function refreshHealth() {
  const pill = document.getElementById("health");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    pill.textContent = data.ok ? `rig ok · ${data.images} images` : "rig fault";
    pill.className = "pill " + (data.ok ? "ok" : "bad");
    renderDevices(data.devices);
  } catch (err) {
    pill.textContent = "server unreachable";
    pill.className = "pill bad";
  }
}

function renderDevices(devices) {
  const body = document.querySelector("#devices tbody");
  body.replaceChildren(
    ...devices.map((d) => {
      const extra = Object.entries(d)
        .filter(([k]) => !["name", "kind", "state"].includes(k))
        .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`)
        .join(" ");
      return el("tr", {}, el("td", {}, d.name), el("td", { class: d.state === "ready" ? "status-pass" : "status-fail" }, d.state), el("td", {}, extra));
    })
  );
}

async function loadOptions() {
  const [targets, procs] = await Promise.all([api("GET", "/api/targets"), api("GET", "/api/processors")]);
  const select = document.getElementById("target-type");
  for (const t of targets.targets) select.append(el("option", { value: t.type, title: t.description }, t.type));
  select.value = "gray_chart";
  const box = document.getElementById("processor-list");
  for (const p of procs.processors) {
    const isDefault = procs.default.includes(p.name);
    const input = el("input", { type: "checkbox", value: p.name });
    input.checked = isDefault;
    input.disabled = isDefault;
    const label = el("label", { title: p.description }, input, ` ${p.name}${p.implemented ? "" : " (planned)"}`);
    label.style.display = "inline-block";
    label.style.marginRight = "0.75rem";
    box.append(label);
  }
}

async function submitCapture(event) {
  event.preventDefault();
  const status = document.getElementById("capture-status");
  let params;
  try {
    params = JSON.parse(document.getElementById("target-params").value || "{}");
  } catch (err) {
    status.textContent = "Target params must be valid JSON";
    return;
  }
  const processors = [...document.querySelectorAll("#processor-list input:checked:not(:disabled)")].map((i) => i.value);
  const tags = document.getElementById("tags").value.split(",").map((t) => t.trim()).filter(Boolean);
  const body = {
    target: { ...params, type: document.getElementById("target-type").value },
    count: Number(document.getElementById("count").value),
    illuminator_level: Number(document.getElementById("light").value),
    lens_position: Number(document.getElementById("lens").value),
    processors,
    tags,
  };
  status.textContent = "Capturing…";
  try {
    const data = await api("POST", "/api/capture", body);
    status.textContent = `Captured ${data.count} image(s)`;
    state.offset = 0;
    await loadGallery();
    if (data.images.length) showDetail(data.images[0].id);
  } catch (err) {
    status.textContent = `Capture failed: ${err.message}`;
  }
  refreshHealth();
}

async function loadGallery() {
  const data = await api("GET", `/api/images?limit=${state.limit}&offset=${state.offset}`);
  state.total = data.total;
  document.getElementById("image-total").textContent = `(${data.total})`;
  const gallery = document.getElementById("gallery");
  gallery.replaceChildren(
    ...data.images.map((img) =>
      el("figure", { onclick: () => showDetail(img.id) }, el("img", { src: `/api/images/${img.id}.png`, alt: img.target, loading: "lazy" }), el("figcaption", {}, `${img.target} · ${img.created_at.slice(11, 19)}`))
    )
  );
  document.getElementById("prev").disabled = state.offset === 0;
  document.getElementById("next").disabled = state.offset + state.limit >= state.total;
}

async function showDetail(id) {
  const data = await api("GET", `/api/images/${id}`);
  state.selected = id;
  document.getElementById("detail-panel").hidden = false;
  document.getElementById("detail-id").textContent = id;
  document.getElementById("detail-img").src = `/api/images/${id}.png`;
  document.getElementById("detail-meta").textContent = JSON.stringify(data.metadata, null, 2);
  const body = document.querySelector("#detail-results tbody");
  body.replaceChildren(
    ...Object.entries(data.checks).map(([name, r]) =>
      el("tr", {}, el("td", {}, name), el("td", { class: `status-${r.status}` }, r.status), el("td", {}, r.score === null ? "–" : Number(r.score).toFixed(3)), el("td", {}, r.details.message || ""))
    )
  );
}

async function deleteSelected() {
  if (!state.selected) return;
  await api("DELETE", `/api/images/${state.selected}`);
  state.selected = null;
  document.getElementById("detail-panel").hidden = true;
  await loadGallery();
}

async function pollEvents() {
  try {
    const data = await api("GET", `/api/events?since=${state.lastEvent}`);
    const list = document.getElementById("events");
    for (const e of data.events) {
      state.lastEvent = Math.max(state.lastEvent, e.seq);
      list.prepend(el("li", {}, `${e.time.slice(11, 19)} [${e.kind}] ${e.message}`));
    }
  } catch (err) {
    /* server restarting; try again on the next tick */
  }
}

async function runSelfTest() {
  const data = await api("POST", "/api/hardware/selftest");
  const failed = data.results.filter((r) => !r.passed).map((r) => r.device);
  document.getElementById("capture-status").textContent = data.passed ? "Self-test passed" : `Self-test failed: ${failed.join(", ")}`;
  refreshHealth();
}

async function pressTrigger() {
  const data = await api("POST", "/api/hardware/trigger/press");
  document.getElementById("capture-status").textContent = data.armed ? `Trigger captured ${data.captured} image(s)` : "Trigger pressed (not armed)";
  loadGallery();
}

document.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("capture-form").addEventListener("submit", submitCapture);
  document.getElementById("selftest").addEventListener("click", runSelfTest);
  document.getElementById("press-trigger").addEventListener("click", pressTrigger);
  document.getElementById("delete-image").addEventListener("click", deleteSelected);
  document.getElementById("prev").addEventListener("click", () => { state.offset = Math.max(0, state.offset - state.limit); loadGallery(); });
  document.getElementById("next").addEventListener("click", () => { state.offset += state.limit; loadGallery(); });
  await Promise.all([loadOptions(), refreshHealth(), loadGallery()]);
  setInterval(pollEvents, 2000);
  setInterval(refreshHealth, 5000);
  pollEvents();
});
