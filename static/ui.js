// Hàm dùng chung cho trang quản lý (admin.html)
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ACT_COLOR = { PICK: "#10b981", VERIFY: "#f59e0b", REJECT: "#ef4444" };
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
    ? rows.map((r) => {
        const pct = Math.max(4, Math.round((r.n / max) * 100));
        return `<div class="bar"><span class="bar-label" title="${esc(label(r))}">${esc(label(r))}</span><div class="bar-track"><i style="width:${pct}%;--c:${color(r)}"></i></div><span class="bar-val">${esc(r.n)}</span></div>`;
      }).join("")
    : '<div class="empty-state">Chưa có dữ liệu thống kê</div>';
}

// Vẽ KPI + 3 biểu đồ vào các phần tử có id <p>kpis, <p>byCat, <p>byAct, <p>byDay
function renderStats(s, p = "") {
  const rate = s.total ? Math.round((s.picked_done / s.total) * 100) + "%" : "–";
  const items = [
    ["Tổng sự kiện", s.total, "#0ea5e9"],
    ["Đã gắp xong", s.picked_done, "#10b981"],
    ["Tỉ lệ gắp xong", rate, "#059669"],
    ["conf trung bình", s.avg_conf ?? "–", "#f97316"],
    ["R trung bình", s.avg_R ?? "–", "#8b5cf6"],
  ];
  $(p + "kpis").innerHTML = items
    .map(([k, v, c]) => `<div class="kpi" style="--kpi-accent:${c}"><span class="kpi-label">${k}</span><b>${esc(v)}</b></div>`)
    .join("");
  bars($(p + "byCat"), s.by_category, (r) => catLabel(r.category), (r) => catColor(r.category));
  bars($(p + "byAct"), s.by_action, (r) => r.action, (r) => ACT_COLOR[r.action] || "#94a3b8");
  bars($(p + "byDay"), s.by_day, (r) => r.day, () => "#0ea5e9");
}
