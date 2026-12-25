import ctypes
import logging
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import uvicorn

# A broken .NET native image crashes clr.dll (exit 80131506) while the
# window library loads System.Diagnostics.Process. Skipping those images
# lets the JIT compile that path, so the window can open.
if os.name == "nt":
    os.environ["COMPLUS_ZapDisable"] = "1"

from neuralcomic import config, pipeline

log = logging.getLogger("neuralcomic")
_instance = None


def _wait_until_ready(worker: threading.Thread) -> None:
    url = f"http://{config.HOST}:{config.PORT}/api/health"
    deadline = time.monotonic() + 20
    while worker.is_alive() and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.15)
    raise RuntimeError(
        f"Neural Comic could not open its window. Port {config.PORT} may already be in use. "
        "Close the other program and try again. Details are in neuralcomic.log."
    )


def _port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((config.HOST, port)) == 0


def _acquire_instance() -> bool:
    global _instance
    if os.name != "nt":
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.CreateMutexW(None, True, "Local\\NeuralComic.single")
    if not handle:
        return True
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return False
    _instance = handle
    return True


def _fail(text: str) -> None:
    log.error(text)
    print(text, file=sys.stderr)
    if "--server" not in sys.argv and os.name == "nt":
        ctypes.windll.user32.MessageBoxW(0, text, "Neural Comic", 0x00000030)


def _needs_webview() -> bool:
    return any("WebView2" in item for item in config.machine_problems())


def _identify_app() -> None:
    if os.name != "nt":
        return
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("NeuralComic.Game")


def main() -> None:
    _identify_app()
    config.ROOT.mkdir(parents=True, exist_ok=True)
    config.configure_logging()
    if not _acquire_instance():
        _fail("Neural Comic is already running.")
        return
    if _port_busy(config.PORT):
        _fail(f"Port {config.PORT} is already in use. Close the other program and start Neural Comic again.")
        return
    if "--server" not in sys.argv and _needs_webview():
        _fail("Neural Comic needs the Microsoft WebView2 runtime. Install it, then start the game again.")
        return

    server_only = "--server" in sys.argv
    # The windowed executable has no stdout/stderr. Use our rotating file
    # handler for the server too, including startup and shutdown failures.
    server = uvicorn.Server(
        uvicorn.Config(
            "neuralcomic.server:app",
            host=config.HOST,
            port=config.PORT,
            log_level="info" if server_only else "warning",
            log_config=None,
        )
    )
    worker = None
    try:
        if server_only:
            server.run()
            return

        import webview

        worker = threading.Thread(target=server.run, name="neuralcomic-server", daemon=True)
        worker.start()
        try:
            _wait_until_ready(worker)
        except RuntimeError as exc:
            _fail(str(exc))
            return
        webview.create_window(
            "Neural Comic",
            f"http://{config.HOST}:{config.PORT}",
            width=1440,
            height=900,
            min_size=(1100, 700),
            maximized=True,
            background_color="#0c0c0c",
            text_select=True,
        )
        webview.start(icon=str(config.icon_path()))
    finally:
        server.should_exit = True
        pipeline.shutdown()
        if worker is not None:
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
