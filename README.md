# Neural Comic

Neural Comic is a single-player interactive story. Choose a world, then pick an action or write your own. A local language model writes the next scene. Art, narration, and music are optional, and each can use a different model.

Generation runs on your PC. The interface listens on `127.0.0.1:7860`. Setup and the model menu use the network for downloads and metadata; story text stays local. This repository contains the source, not the executable, inference tools, or model weights.

## Play

Download [NeuralComic-build-7.zip](https://github.com/tonism/neuralcomic/releases/download/build-7/NeuralComic-build-7.zip) from the [Build 7 release](https://github.com/tonism/neuralcomic/releases/tag/build-7). Unzip it, open the `NeuralComic` folder, read [PLAYER.txt](PLAYER.txt), and start `NeuralComic.exe`. The first launch downloads the story and page tools. Inference tools and model weights are not in the zip.

## Run from source

Use 64-bit Windows 10 or 11, a current NVIDIA driver, and Microsoft WebView2 for the desktop window. Memory and disk requirements depend on the models you choose. Start with a small story model and leave the other three roles off if memory is limited.

In PowerShell, from the repository root:

```powershell
.\scripts\vendor.ps1
.\vendor\python\python.exe -m neuralcomic
```

The script installs Python 3.12 and [the application dependencies](requirements.txt) under `vendor\python`. The first launch downloads the story and page tools. When Preparing finishes, open the model menu, choose a story model, and confirm the download. Voice and music tools install on demand. Where a publisher supplies a supported checksum, the downloader checks it.

For browser development, run `.\vendor\python\python.exe -m neuralcomic --server` and open [the local UI](http://127.0.0.1:7860/). No frontend build is required. The story and art servers use loopback ports 8091 and 8092. Close other copies before starting the game.

By default, saves, downloads, logs, and settings live next to the source or executable. Set `$env:NEURALCOMIC_ROOT` to an absolute path **before launch** to use a separate game folder, including a separate `vendor` directory. See [PLAYER.txt](PLAYER.txt) for player instructions.

## How a turn works

1. [The browser UI](neuralcomic/static/app.js) posts a theme or action to [FastAPI](neuralcomic/server.py). The server returns a job ID immediately; the UI polls [job progress](neuralcomic/jobs.py) while the turn runs.
2. [The pipeline](neuralcomic/pipeline.py) owns one turn at a time. It pins the selected models and devices, then asks the language model for structured output. [The director](neuralcomic/director.py) builds prompts, validates replies, and applies story state.
3. [The session store](neuralcomic/session_store.py) writes the new text to `saves/<id>/session.json` **before** generation of optional media. [The media coordinator](neuralcomic/scene_media.py) draws the page and records narration together when those loads fit in memory at the same time. If they do not fit, narration waits until the page has left. A CPU loop can share that draw; a GPU loop follows it. A hold only moves the loop already playing into the new scene folder, so that scene does not compose music. Only the coordinator publishes completed pieces. A retry can finish missing media without replaying a decision.
4. Choices appear when the pieces marked to hold the scene are ready. Other pieces can finish while the player reads. [The audio player](neuralcomic/static/scene-audio.js) owns narration, loop transitions, and teardown. After a successful turn the transcript remains, but older scene media is pruned.

[Model selection](neuralcomic/runtime_models.py) estimates what will fit. [Residency](neuralcomic/residency.py) checks live memory before loading a model. [Engine adapters](neuralcomic/engines/) own the external tools. Keep estimation separate from actual admission: free memory can change between a menu click and the next turn.

## Configuration

- [models.json](models.json) lists available models. Startup refreshes shipped entries from `MODEL_CATALOG` in [config.py](neuralcomic/config.py) and keeps player additions. [models.py](neuralcomic/models.py) parses entries and handles transfers; [model_metadata.py](neuralcomic/model_metadata.py) caches remote file information. `runtime-models.json` stores local selections.
- [story.json](story.json) controls sampling and story-state limits. Startup fills missing defaults without replacing player values.
- [tools.json](tools.json) pins tool downloads. [setup_tools.py](neuralcomic/setup_tools.py) handles native tools; [python_setup.py](neuralcomic/python_setup.py) bootstraps the optional Python runtimes. The scripts in [tools/](tools/) run in those interpreters.

## Tests

Use Python 3.12 and Node.js 24. No model weights or running game are needed. From a source checkout with the developer Python installed:

```powershell
.\vendor\python\python.exe -m pip install -r requirements-dev.txt
.\vendor\python\python.exe -m ruff check neuralcomic tests tools lab
.\vendor\python\python.exe -m ruff format --check neuralcomic tests tools lab
.\vendor\python\python.exe -m unittest discover -s tests
node --test tests/*.test.js
```

The Python suite exercises turns, failure recovery, downloads, and scheduling with stand-in engines. The Node tests exercise scene transitions and audio with simulated browser APIs. The [lab scripts](lab/) are separate experiments that use a real model.

## Build the Windows launcher

Close the source-folder game, then run:

```powershell
.\vendor\python\python.exe -m pip install pyinstaller
.\vendor\python\python.exe -m PyInstaller --noconfirm --distpath build\pyi-dist --workpath build\pyi-work neuralcomic.spec
Copy-Item .\build\pyi-dist\NeuralComic.exe .\NeuralComic.exe -Force
```

The launcher embeds the Python code and static assets. Rebuild after editing them. To update an installed game, replace `NeuralComic.exe` and leave `saves\` and `vendor\` in place.

## License

The game's own code is [MIT](LICENSE). Copyright (c) 2026 Tõnis Markus.

Programs and model weights the game downloads keep their own licenses. Those are listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). They are not part of this MIT grant, and the weights are not in this repository.
