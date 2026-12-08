const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (id) => document.getElementById(id);
const running = $("running");
const locked = $("locked");
const opacity = $("opacity");
const segmented = { fontSize: $("fontSize"), lines: $("lines") };
const style = { fontSize: 26, lines: 2, opacity: 0.78 };
const record = $("record");
let recordingSince = null; // Date.now() when recording started
let lastResult = "";

function showRecording() {
  record.classList.toggle("on", recordingSince !== null);
  $("recordLabel").textContent = recordingSince === null ? "Начать" : "Стоп";
  if (recordingSince === null) {
    $("recStatus").textContent = lastResult || "весь текст — в один файл";
    return;
  }
  const s = Math.floor((Date.now() - recordingSince) / 1000);
  $("recStatus").textContent = `идёт запись · ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
setInterval(() => recordingSince !== null && showRecording(), 500);

record.addEventListener("click", async () => {
  if (recordingSince === null) {
    await invoke("start_recording");
    recordingSince = Date.now();
    lastResult = "";
  } else {
    recordingSince = null;
    try {
      const name = await invoke("stop_recording");
      lastResult = name ? "файл в Документах → Zaya Speech" : "ничего не записано";
    } catch (e) {
      lastResult = `не удалось сохранить: ${e}`;
    }
  }
  showRecording();
  show();
});

// Highlights the button closest to the current value (an older saved font size may lie between).
function select(control, value) {
  const buttons = [...control.querySelectorAll("button")];
  const best = buttons.reduce((a, b) => (Math.abs(b.value - value) < Math.abs(a.value - value) ? b : a));
  for (const b of buttons) b.classList.toggle("active", b === best);
}

function show() {
  select(segmented.fontSize, style.fontSize);
  select(segmented.lines, style.lines);
  opacity.value = Math.round(style.opacity * 100);
  opacity.style.setProperty("--fill", `${opacity.value}%`);
  $("opacityValue").textContent = `${opacity.value}%`;
  $("status").textContent = running.checked
    ? "включены"
    : recordingSince !== null ? "скрыты, запись продолжается" : "выключены";
}

function applyStyle() {
  show();
  invoke("set_style", style);
}

async function load() {
  const s = await invoke("panel_state");
  Object.assign(style, { fontSize: s.fontSize, lines: s.lines, opacity: s.opacity });
  running.checked = !s.paused;
  locked.checked = s.locked;
  recordingSince = s.recording === null ? null : Date.now() - s.recording * 1000;
  show();
  showRecording();
}

for (const [key, control] of Object.entries(segmented)) {
  control.addEventListener("click", (e) => {
    if (!(e.target instanceof HTMLButtonElement)) return;
    style[key] = Number(e.target.value);
    applyStyle();
  });
}
// Applied while dragging, so the caption background changes live.
opacity.addEventListener("input", () => {
  style.opacity = opacity.value / 100;
  applyStyle();
});
running.addEventListener("change", () => {
  show();
  invoke("set_paused", { paused: !running.checked });
});
locked.addEventListener("change", () => invoke("set_locked", { locked: locked.checked }));
$("reset").addEventListener("click", () => invoke("reset_position"));
$("quit").addEventListener("click", () => invoke("quit"));

listen("panel-shown", load);
load();
