const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { getCurrentWindow } = window.__TAURI__.window;

const box = document.getElementById("box");
const para = document.querySelector("#text p");
const finalEl = document.getElementById("final");
const pendingEl = document.getElementById("pending");
let shownFinal = "";
let captions = { final: "", pending: "" };
let preview = false;

// Shown while the settings window is open and nobody is speaking.
const SAMPLE = {
  final: "Так будут выглядеть субтитры. Подтверждённый текст белый,",
  pending: " а ещё не подтверждённый — серый.",
};

function applyStyle({ fontSize, lines, opacity }) {
  document.documentElement.style.setProperty("--font-size", `${fontSize}px`);
  document.documentElement.style.setProperty("--lines", lines);
  document.documentElement.style.setProperty("--opacity", opacity);
}

// Newly confirmed text is appended as its own span (which fades from grey to white); the rest of
// the paragraph is left untouched. Anything else (cleared or trimmed text) is redrawn as a whole.
function renderFinal(final) {
  const appended = Boolean(shownFinal) && final.startsWith(shownFinal);
  if (appended) {
    const added = final.slice(shownFinal.length);
    if (added) {
      const span = document.createElement("span");
      span.className = "settled";
      span.textContent = added;
      finalEl.append(span);
    }
  } else {
    finalEl.textContent = final;
  }
  shownFinal = final;
  return appended;
}

// When the paragraph gets taller (a line was added), start it at its old position and let it glide
// up, instead of jumping by a whole line. It never gets shorter while text is shown: when the grey
// tail shrinks back, a blank line stays at the bottom instead of the text bouncing down and up.
function glide(update) {
  const before = para.offsetHeight;
  const offset = new DOMMatrix(getComputedStyle(para).transform).m42;
  para.style.minHeight = "";
  const continued = update();
  if (continued && para.offsetHeight < before) para.style.minHeight = `${before}px`;
  const delta = para.offsetHeight - before;
  if (!before || !delta) return;
  para.style.transition = "none";
  para.style.transform = `translateY(${delta + offset}px)`;
  para.offsetHeight; // commit the start position before animating
  para.style.transition = "transform 0.35s ease-out";
  para.style.transform = "";
}

function render() {
  const empty = !captions.final.trim() && !captions.pending.trim();
  let { final, pending } = preview && empty ? SAMPLE : captions;
  final = final.trimStart();
  glide(() => {
    pendingEl.textContent = final ? pending : pending.trimStart();
    return renderFinal(final);
  });
  box.classList.toggle("empty", !final.trim() && !pending.trim());
}

document.querySelector(".grip.west").addEventListener("mousedown", () => getCurrentWindow().startResizeDragging("West"));
document.querySelector(".grip.east").addEventListener("mousedown", () => getCurrentWindow().startResizeDragging("East"));

listen("captions", (e) => {
  captions = e.payload;
  render();
});
listen("style", (e) => applyStyle(e.payload));
listen("preview", (e) => {
  preview = e.payload;
  render();
});
invoke("initial_state").then(([style, initial, previewing]) => {
  applyStyle(style);
  captions = initial;
  preview = previewing;
  render();
});
