//! Zaya Speech: live captions for any audio playing on the computer.

pub mod asr;
pub mod audio;
pub mod engine;
pub mod model;
mod onnx;
pub mod streaming;
pub mod transcript;
pub mod vad;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tauri::tray::{MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, LogicalSize, Manager, PhysicalPosition, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

use engine::{Captions, Recording};
use transcript::Transcript;

const OVERLAY: &str = "overlay";
const PANEL: &str = "panel";

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    x: Option<i32>,
    y: Option<i32>,
    width: f64,
    font_size: f64,
    lines: u32,
    /// Opacity of the caption box background, 0..1.
    opacity: f64,
    locked: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { x: None, y: None, width: 900.0, font_size: 26.0, lines: 2, opacity: 0.78, locked: false }
    }
}

impl Settings {
    fn height(&self) -> f64 {
        (self.font_size * 1.3 * self.lines as f64 + 24.0).round()
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Style {
    font_size: f64,
    lines: u32,
    opacity: f64,
}

struct State {
    settings: Mutex<Settings>,
    captions: Mutex<Captions>,
    paused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// While the panel is open the overlay shows sample text, so changes are visible.
    preview: AtomicBool,
    panel_hidden_at: Mutex<Instant>,
    recording: Recording,
    recording_started: Mutex<Option<Instant>>,
    path: PathBuf,
}

impl State {
    fn save(&self) {
        let s = self.settings.lock().unwrap().clone();
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(&self.path, serde_json::to_string_pretty(&s).unwrap());
    }

    fn style(&self) -> Style {
        let s = self.settings.lock().unwrap();
        Style { font_size: s.font_size, lines: s.lines, opacity: s.opacity }
    }
}

#[tauri::command]
fn initial_state(state: tauri::State<State>) -> (Style, Captions, bool) {
    (state.style(), state.captions.lock().unwrap().clone(), state.preview.load(Ordering::Relaxed))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PanelState {
    font_size: f64,
    lines: u32,
    opacity: f64,
    paused: bool,
    locked: bool,
    /// Seconds since recording started, if recording.
    recording: Option<f64>,
}

#[tauri::command]
fn panel_state(state: tauri::State<State>) -> PanelState {
    let s = state.settings.lock().unwrap();
    PanelState {
        font_size: s.font_size,
        lines: s.lines,
        opacity: s.opacity,
        paused: state.paused.load(Ordering::Relaxed),
        locked: s.locked,
        recording: state.recording_started.lock().unwrap().map(|t| t.elapsed().as_secs_f64()),
    }
}

#[tauri::command]
fn set_style(app: AppHandle, font_size: f64, lines: u32, opacity: f64) {
    restyle(&app, |s| {
        s.font_size = font_size;
        s.lines = lines;
        s.opacity = opacity;
    });
}

#[tauri::command]
fn set_paused(app: AppHandle, paused: bool) {
    app.state::<State>().paused.store(paused, Ordering::Relaxed);
    // Paused captions are hidden completely, sample text included.
    set_preview(&app, !paused);
}

#[tauri::command]
fn set_locked(app: AppHandle, locked: bool) {
    let state = app.state::<State>();
    state.settings.lock().unwrap().locked = locked;
    state.save();
    update_click_through(&app);
}

#[tauri::command]
fn reset_position(app: AppHandle) {
    if let Some(win) = app.get_webview_window(OVERLAY) {
        let s = app.state::<State>().settings.lock().unwrap().clone();
        let _ = place_default(&win, &s);
    }
}

const TRAY_ICON: &[u8] = include_bytes!("../icons/tray.png");
const TRAY_ICON_RECORDING: &[u8] = include_bytes!("../icons/tray-recording.png");

/// The tray badge turns red while recording. Normally it is a template image: macOS paints it
/// black or white to match the menu bar.
fn set_tray_recording(app: &AppHandle, on: bool) {
    let bytes = if on { TRAY_ICON_RECORDING } else { TRAY_ICON };
    if let (Some(tray), Ok(icon)) = (app.tray_by_id("tray"), tauri::image::Image::from_bytes(bytes)) {
        let _ = if on { tray.set_icon(Some(icon)) } else { tray.set_icon_templated(Some(icon)) };
        let _ = tray.set_tooltip(Some(if on { "Zaya Speech — идёт запись" } else { "Zaya Speech — субтитры" }));
    }
}

#[tauri::command]
fn start_recording(app: AppHandle) {
    let state = app.state::<State>();
    *state.recording.lock().unwrap() = Some(Transcript::default());
    *state.recording_started.lock().unwrap() = Some(Instant::now());
    set_tray_recording(&app, true);
}

/// Stops recording and saves the text; returns the file name, or None if nothing was said.
#[tauri::command]
fn stop_recording(app: AppHandle) -> Result<Option<String>, String> {
    let path = save_recording(&app).map_err(|e| format!("{e:#}"))?;
    if let Some(path) = &path {
        reveal(path);
    }
    Ok(path.and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())))
}

/// Writes the recorded text to Documents/Zaya Speech/Субтитры <date time>.txt.
fn save_recording(app: &AppHandle) -> anyhow::Result<Option<PathBuf>> {
    let state = app.state::<State>();
    let Some(transcript) = state.recording.lock().unwrap().take() else { return Ok(None) };
    set_tray_recording(app, false);
    let started = state.recording_started.lock().unwrap().take();
    let text = transcript.finish();
    if text.is_empty() {
        return Ok(None);
    }
    let dir = app.path().document_dir()?.join("Zaya Speech");
    std::fs::create_dir_all(&dir)?;
    let when = chrono::Local::now() - started.map_or(chrono::Duration::zero(), |t| chrono::Duration::from_std(t.elapsed()).unwrap_or_default());
    let mut path = dir.join(format!("Субтитры {}.txt", when.format("%Y-%m-%d %H-%M")));
    for n in 2.. {
        if !path.exists() {
            break;
        }
        path = dir.join(format!("Субтитры {} ({n}).txt", when.format("%Y-%m-%d %H-%M")));
    }
    std::fs::write(&path, text)?;
    Ok(Some(path))
}

/// Shows the file in Finder / Explorer.
fn reveal(path: &std::path::Path) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg("/select,").arg(path).spawn();
}

#[tauri::command]
fn quit(app: AppHandle) {
    if let Err(e) = save_recording(&app) {
        eprintln!("saving recording: {e:#}");
    }
    app.exit(0);
}

/// The caption box takes the mouse only while it shows text and is not locked; otherwise clicks
/// pass through to whatever is underneath.
fn update_click_through(app: &AppHandle) {
    let state = app.state::<State>();
    let empty = {
        let c = state.captions.lock().unwrap();
        c.final_text.is_empty() && c.pending.is_empty()
    };
    let empty = empty && !state.preview.load(Ordering::Relaxed);
    let locked = state.settings.lock().unwrap().locked;
    if let Some(win) = app.get_webview_window(OVERLAY) {
        let _ = win.set_ignore_cursor_events(empty || locked);
    }
}

fn place_default(win: &WebviewWindow, settings: &Settings) -> tauri::Result<()> {
    if let Some(m) = win.primary_monitor()? {
        let area = m.work_area();
        let scale = m.scale_factor();
        let w = (settings.width * scale) as i32;
        let h = (settings.height() * scale) as i32;
        let x = area.position.x + (area.size.width as i32 - w) / 2;
        let y = area.position.y + area.size.height as i32 - h - (60.0 * scale) as i32;
        win.set_position(PhysicalPosition::new(x, y))?;
    }
    Ok(())
}

/// Applies the font size / line count / opacity: resizes the window keeping its bottom edge in place.
fn restyle(app: &AppHandle, change: impl FnOnce(&mut Settings)) {
    let state = app.state::<State>();
    let Some(win) = app.get_webview_window(OVERLAY) else { return };
    let (Ok(pos), Ok(size), Ok(scale)) = (win.outer_position(), win.outer_size(), win.scale_factor()) else { return };
    let new_h = {
        let mut s = state.settings.lock().unwrap();
        change(&mut s);
        s.font_size = s.font_size.clamp(12.0, 72.0);
        s.lines = s.lines.clamp(2, 4);
        s.opacity = s.opacity.clamp(0.0, 1.0);
        s.width = size.width as f64 / scale;
        s.height()
    };
    let bottom = pos.y + size.height as i32;
    let _ = win.set_size(LogicalSize::new(size.width as f64 / scale, new_h));
    let _ = win.set_position(PhysicalPosition::new(pos.x, bottom - (new_h * scale) as i32));
    let _ = app.emit_to(OVERLAY, "style", state.style());
    state.save();
}

#[cfg(target_os = "macos")]
fn float_above_everything(win: &WebviewWindow) {
    use objc2_app_kit::{NSWindow, NSWindowCollectionBehavior};
    let Ok(ptr) = win.ns_window() else { return };
    let ns: &NSWindow = unsafe { &*(ptr as *const NSWindow) };
    ns.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle
            | NSWindowCollectionBehavior::FullScreenAuxiliary,
    );
    ns.setLevel(25); // NSStatusWindowLevel: above regular and full-screen windows
    ns.setHidesOnDeactivate(false);
}

fn set_preview(app: &AppHandle, on: bool) {
    app.state::<State>().preview.store(on, Ordering::Relaxed);
    let _ = app.emit_to(OVERLAY, "preview", on);
    update_click_through(app);
}

fn hide_panel(app: &AppHandle) {
    if let Some(panel) = app.get_webview_window(PANEL) {
        if panel.is_visible().unwrap_or(false) {
            let _ = panel.hide();
            *app.state::<State>().panel_hidden_at.lock().unwrap() = Instant::now();
            set_preview(app, false);
        }
    }
}

/// Shows the panel next to the tray icon: below it when the icon is at the top of the screen
/// (macOS menu bar), above it when at the bottom (Windows taskbar).
fn show_panel(app: &AppHandle, icon: tauri::Rect) {
    let Some(panel) = app.get_webview_window(PANEL) else { return };
    let scale = panel.scale_factor().unwrap_or(1.0);
    let pos = icon.position.to_physical::<i32>(scale);
    let size = icon.size.to_physical::<i32>(scale);
    let Ok(panel_size) = panel.outer_size() else { return };
    let (w, h) = (panel_size.width as i32, panel_size.height as i32);
    let gap = (6.0 * scale) as i32;
    let mut x = pos.x + size.width / 2 - w / 2;
    let mut y = pos.y + size.height + gap;
    if let Ok(Some(m)) = app.monitor_from_point(pos.x as f64, pos.y as f64) {
        let area = m.work_area();
        let (left, top) = (area.position.x, area.position.y);
        let (right, bottom) = (left + area.size.width as i32, top + area.size.height as i32);
        if pos.y > (top + bottom) / 2 {
            y = pos.y - h - gap;
        }
        x = x.clamp(left + gap, (right - w - gap).max(left + gap));
        y = y.clamp(top, (bottom - h).max(top));
    }
    let _ = panel.set_position(PhysicalPosition::new(x, y));
    let _ = panel.show();
    let _ = panel.set_focus();
    let _ = app.emit_to(PANEL, "panel-shown", ());
    set_preview(app, !app.state::<State>().paused.load(Ordering::Relaxed));
}

fn build_panel(app: &AppHandle) -> tauri::Result<()> {
    let panel = WebviewWindowBuilder::new(app, PANEL, WebviewUrl::App("panel.html".into()))
        .title("Zaya Speech")
        .inner_size(300.0, 380.0)
        .resizable(false)
        .transparent(true)
        .decorations(false)
        .always_on_top(true)
        .visible_on_all_workspaces(true)
        .skip_taskbar(true)
        .visible(false)
        .build()?;
    #[cfg(target_os = "macos")]
    float_above_everything(&panel);
    let handle = app.clone();
    panel.on_window_event(move |event| {
        if let WindowEvent::Focused(false) = event {
            hide_panel(&handle);
        }
    });
    Ok(())
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    TrayIconBuilder::with_id("tray")
        .icon_templated(tauri::image::Image::from_bytes(TRAY_ICON)?)
        .tooltip("Zaya Speech — субтитры")
        .on_tray_icon_event(|tray, event| {
            let TrayIconEvent::Click { rect, button_state: MouseButtonState::Up, .. } = event else { return };
            let app = tray.app_handle();
            let visible = app.get_webview_window(PANEL).is_some_and(|p| p.is_visible().unwrap_or(false));
            // A click on the icon first takes focus away from the open panel, which hides it; that
            // same click must not reopen it.
            let just_hidden = app.state::<State>().panel_hidden_at.lock().unwrap().elapsed() < Duration::from_millis(300);
            if visible {
                hide_panel(app);
            } else if !just_hidden {
                show_panel(app, rect);
            }
        })
        .build(app)?;
    Ok(())
}

pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            initial_state,
            panel_state,
            set_style,
            set_paused,
            set_locked,
            reset_position,
            start_recording,
            stop_recording,
            quit
        ])
        .setup(|app| {
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory); // no Dock icon

            let path = app.path().app_config_dir()?.join("settings.json");
            let mut settings: Settings =
                std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
            settings.lines = settings.lines.clamp(2, 4);
            let paused = engine::paused_flag();
            let recording = Recording::default();
            app.manage(State {
                settings: Mutex::new(settings.clone()),
                captions: Mutex::new(Captions::default()),
                paused: paused.clone(),
                preview: AtomicBool::new(false),
                recording: recording.clone(),
                recording_started: Mutex::new(None),
                panel_hidden_at: Mutex::new(Instant::now().checked_sub(Duration::from_secs(1)).unwrap_or_else(Instant::now)),
                path,
            });

            let win = WebviewWindowBuilder::new(app, OVERLAY, WebviewUrl::App("index.html".into()))
                .title("Zaya Speech")
                .inner_size(settings.width, settings.height())
                .min_inner_size(300.0, 40.0)
                .transparent(true)
                .decorations(false)
                .shadow(false)
                .always_on_top(true)
                .visible_on_all_workspaces(true)
                .skip_taskbar(true)
                .focused(false)
                .build()?;
            match (settings.x, settings.y) {
                (Some(x), Some(y)) => win.set_position(PhysicalPosition::new(x, y))?,
                _ => place_default(&win, &settings)?,
            }
            #[cfg(target_os = "macos")]
            float_above_everything(&win);

            let handle = app.handle().clone();
            win.on_window_event(move |event| {
                let state = handle.state::<State>();
                match event {
                    WindowEvent::Moved(p) => {
                        let mut s = state.settings.lock().unwrap();
                        (s.x, s.y) = (Some(p.x), Some(p.y));
                    }
                    WindowEvent::Resized(size) => {
                        if let Some(win) = handle.get_webview_window(OVERLAY) {
                            let scale = win.scale_factor().unwrap_or(1.0);
                            state.settings.lock().unwrap().width = size.width as f64 / scale;
                        }
                    }
                    _ => return,
                }
                state.save();
            });

            build_panel(app.handle())?;
            build_tray(app.handle())?;

            let data_dir = app.path().app_data_dir()?;
            let handle = app.handle().clone();
            engine::spawn(data_dir, paused, recording, move |captions| {
                *handle.state::<State>().captions.lock().unwrap() = captions.clone();
                let _ = handle.emit_to(OVERLAY, "captions", captions);
                update_click_through(&handle);
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Zaya Speech");
}
