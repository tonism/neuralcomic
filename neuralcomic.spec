# -*- mode: python ; coding: utf-8 -*-
"""Windowed NeuralComic.exe. Models stay in vendor/ beside the executable."""

from PyInstaller.utils.hooks import collect_submodules

hidden = []
for package in ("neuralcomic", "uvicorn", "webview", "fastapi", "starlette", "anyio"):
    hidden += collect_submodules(package)

a = Analysis(
    ["neuralcomic/__main__.py"],
    pathex=["."],
    binaries=[],
    datas=[
        ("neuralcomic/static", "neuralcomic/static"),
        ("neuralcomic/assets/neuralcomic.ico", "neuralcomic/assets"),
        ("models.json", "."),
        ("tools.json", "."),
        ("PLAYER.txt", "."),
        ("THIRD_PARTY_NOTICES.txt", "."),
        ("LICENSE", "."),
        ("tools/chatterbox_run.py", "tools"),
        ("tools/vox_run.py", "tools"),
        ("tools/ace_step_run.py", "tools"),
        ("tools/narrator.wav", "tools"),
    ],
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="NeuralComic",
    icon="neuralcomic/assets/neuralcomic.ico",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
