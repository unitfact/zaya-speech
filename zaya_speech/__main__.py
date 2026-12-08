"""Live captions for any audio playing on the computer.

    zaya-speech                            # subtitles overlay for system audio
    zaya-speech --console                  # print to the terminal instead
    zaya-speech --file talk.wav --console  # test on a file in real time
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import tempfile
import time
import traceback

from .asr import load_asr
from .audio import list_devices, open_source
from .engine import Captions, Engine


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="zaya-speech", description="Живые субтитры для любого звука на компьютере")
    ap.add_argument("--backend", choices=["parakeet", "whisper"], default="parakeet",
                    help="parakeet — минимальная задержка (по умолчанию); whisper — large-v3-turbo")
    ap.add_argument("--lang", choices=["auto", "ru", "en"], default="auto", help="язык (только для whisper)")
    ap.add_argument("--device", help="часть имени аудиоустройства (см. --list-devices)")
    ap.add_argument("--mic", action="store_true", help="слушать микрофон вместо звука системы")
    ap.add_argument("--file", help="WAV-файл, проигрывается в реальном времени (для теста)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--console", action="store_true", help="выводить субтитры в терминал")
    ap.add_argument("--font-size", type=int, default=26)
    ap.add_argument("--lines", type=int, default=2)
    ap.add_argument("--position", choices=["bottom", "top"], default="bottom")
    ap.add_argument("--margin", type=int, default=60, help="отступ от края экрана, px")
    ap.add_argument("--providers", nargs="*", help="ONNX Runtime providers для parakeet, напр. DmlExecutionProvider")
    return ap.parse_args()



def main() -> None:
    args = parse_args()
    if args.list_devices:
        list_devices()
    elif args.console:
        source, asr = load(args)
        run_console(asr, source)
    else:
        run_overlay(args)


def load(args):
    source = open_source(args.file, args.device, args.mic)
    print(f"Источник звука: {source.name}", flush=True)
    print(f"Загрузка модели {args.backend}…", flush=True)
    t = time.time()
    asr = load_asr(args.backend, None if args.lang == "auto" else args.lang, args.providers)
    print(f"Модель загружена за {time.time() - t:.1f} с", flush=True)
    return source, asr


def run_console(asr, source) -> None:
    lags: list[float] = []
    first_seen: list[float] = []

    def on_update(upd, stream_t):
        for w in upd.committed:
            lags.append(stream_t - w.end)
            print(w.text, end="", flush=True)
        if upd.endpoint:
            print(flush=True)
        if upd.pending:
            first_seen.append(stream_t - upd.pending[-1].end)

    engine = Engine(asr, on_update)
    engine.start()
    source.start(engine.push)
    try:
        if hasattr(source, "finished"):
            source.finished.wait()
            time.sleep(2.0)
        else:
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    source.stop()
    engine.stop()
    print()
    if lags:
        print(f"\nЗадержка финального текста: медиана {statistics.median(lags):.2f} с, "
              f"90% {sorted(lags)[int(len(lags) * 0.9)]:.2f} с")
    if first_seen:
        print(f"Задержка предварительного текста: медиана {statistics.median(first_seen):.2f} с")


def run_overlay(args) -> None:
    from PySide6.QtCore import QLockFile, QObject, QTimer, Signal
    from PySide6.QtGui import QAction, QIcon
    from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

    from .overlay import CaptionOverlay, make_icon

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(QIcon(make_icon(64)))

    lock = QLockFile(os.path.join(tempfile.gettempdir(), "zaya_speech.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(None, "Субтитры", "Субтитры уже работают.\n\nЗначок «CC» — внизу справа, возле часов.")
        return

    overlay = CaptionOverlay(args.font_size, args.lines, args.margin, args.position)
    overlay.show()
    overlay.set_text("", "Загружаю распознавание речи…")
    app.processEvents()
    try:
        source, asr = load(args)
    except Exception as e:
        traceback.print_exc()
        overlay.hide()
        QMessageBox.critical(None, "Субтитры", f"Не получилось запустить субтитры.\n\n{e}\n\nПодробности — в терминале.")
        return
    captions = Captions()

    class Bridge(QObject):
        updated = Signal(object)

    bridge = Bridge()

    def on_update(upd, stream_t):
        bridge.updated.emit(upd)  # called from the worker thread; delivered on the GUI thread

    def apply(upd):
        if captions.apply(upd):
            overlay.set_text(captions.final, captions.pending)

    bridge.updated.connect(apply)

    def tick():
        if captions.expired() and (captions.final or captions.pending):
            captions.clear()
            overlay.set_text("", "")

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(500)

    engine = Engine(asr, on_update)
    engine.start()
    source.start(engine.push)

    # Tray menu: the overlay itself is click-through, so all controls live here.
    tray = QSystemTrayIcon(QIcon(make_icon(64)))
    tray.setToolTip(f"Субтитры — {source.name}")
    menu = QMenu()

    def toggle_pause():
        engine.paused = not engine.paused
        pause_act.setText("Продолжить" if engine.paused else "Пауза")
        if engine.paused:
            captions.clear()
            overlay.set_text("", "")

    def toggle_visible():
        overlay.setVisible(not overlay.isVisible())

    pause_act = QAction("Пауза", menu, triggered=toggle_pause)
    menu.addAction(pause_act)
    menu.addAction(QAction("Скрыть / показать", menu, triggered=toggle_visible))
    menu.addAction(QAction("Шрифт крупнее", menu, triggered=lambda: overlay.set_font_size(overlay.font_size() + 2)))
    menu.addAction(QAction("Шрифт мельче", menu, triggered=lambda: overlay.set_font_size(overlay.font_size() - 2)))
    menu.addSeparator()
    menu.addAction(QAction("Выход", menu, triggered=app.quit))
    tray.setContextMenu(menu)
    tray.show()
    tray.showMessage("Субтитры включены", "Управление — правой кнопкой по значку «CC».", QIcon(make_icon(64)), 4000)

    captions.pending = "Субтитры включены — ждём речь…"
    captions.last_change = time.monotonic()
    overlay.set_text("", captions.pending)
    try:
        app.exec()
    finally:
        source.stop()
        engine.stop()


if __name__ == "__main__":
    main()
