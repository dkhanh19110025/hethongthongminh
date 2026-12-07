// Hàm dùng chung cho dashboard.html và admin.html
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ACT_COLOR = { PICK: "#34d399", VERIFY: "#fbbf24", REJECT: "#f87171" };
let CATS = [];

async function get(url) {
  const r = await fetch(url);
  if (r.status === 401) location = "/login";
  return r.json();
}
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  if (r.status === 401) location = "/login";
  return { ok: r.ok, j: await r.json().catch(() => ({})) };
}
const catLabel = (id) => (CATS.find((c) => c.name === id) || { label: id || "?" }).label;
const catColor = (id) => (CATS.find((c) => c.name === id) || { color: "#94a3b8" }).color;

async function loadMe() {
  const me = await get("/api/me");
  $("who").innerHTML = `${esc(me.user)} <span class="badge ${me.role === "admin" ? "admin" : ""}">${me.role === "admin" ? "Admin" : "Người dùng"}</span>`;
  return me;
}
async function logout() {
  await post("/api/logout");
  location = "/login";
}

function bars(el, rows, label, color) {
  const max = Math.max(1, ...rows.map((r) => r.n));
  el.innerHTML = rows.length
    ? rows.map((r) => `<div class="bar"><span>${esc(label(r))}</span><i style="width:${(r.n / max) * 60}%;--c:${color(r)}"></i><span>${r.n}</span></div>`).join("")
    : '<span class="muted">Chưa có dữ liệu</span>';
}

// Vẽ KPI + 3 biểu đồ vào các phần tử có id <p>kpis, <p>byCat, <p>byAct, <p>byDay
function renderStats(s, p = "") {
  const rate = s.total ? Math.round((s.picked_done / s.total) * 100) + "%" : "–";
  $(p + "kpis").innerHTML = [["Tổng sự kiện", s.total], ["Đã gắp xong", s.picked_done], ["Tỉ lệ gắp xong", rate],
    ["conf trung bình", s.avg_conf ?? "–"], ["R trung bình", s.avg_R ?? "–"]]
    .map(([k, v]) => `<div class="card">${k}<b>${esc(v)}</b></div>`).join("");
  bars($(p + "byCat"), s.by_category, (r) => catLabel(r.category), (r) => catColor(r.category));
  bars($(p + "byAct"), s.by_action, (r) => r.action, (r) => ACT_COLOR[r.action] || "#94a3b8");
  bars($(p + "byDay"), s.by_day, (r) => r.day, () => "#7dd3fc");
}
