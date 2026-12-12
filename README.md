# Neural Comic

A comic that plays on your computer. A local model writes the story, draws the page, speaks it, and plays a music loop. The story stays on this machine. The game listens only on `127.0.0.1`, port 7860.

This repository is the source. It does not contain the game executable, the downloaded tools, or the model weights.

## Play

You need Windows, a current NVIDIA driver, and the Microsoft WebView2 runtime. WebView2 is already on most Windows 10 and 11 PCs. A PC with 6 GB of memory can play.

From a source checkout:

```
scripts\vendor.ps1
vendor\python\python.exe -m neuralcomic
```

`scripts\vendor.ps1` installs the developer Python into `vendor\python` and the packages in `requirements.txt`. The first launch downloads the story, page, and narration tools. That is a few gigabytes, and it shows on a Preparing screen. A download is checked against the checksum published with that file. Open the model menu and choose a story model. The game asks before it downloads a file. Adding a model in `models.json` does not require a checksum.

`vendor\python\python.exe -m neuralcomic --server` serves the same page without opening the window.

Player notes for a built copy are in [PLAYER.txt](PLAYER.txt). Stories are saved in `saves\` next to the game. `models.json` is the model menu. `tools.json` is the list of tool downloads. `story.json` holds the story knobs.

## Build the exe

The player runs `NeuralComic.exe` next to these files. Build it with [PyInstaller](https://pyinstaller.org/) from the developer Python:

```
vendor\python\python.exe -m pip install pyinstaller
vendor\python\python.exe -m PyInstaller --noconfirm --distpath build\pyi-dist --workpath build\pyi-work neuralcomic.spec
copy build\pyi-dist\NeuralComic.exe NeuralComic.exe
```

Replacing `NeuralComic.exe` is the update. Leave `saves\` and `vendor\` where they are.

## Tests

```
vendor\python\python.exe -m unittest discover -s tests
```

## License

The game's own code is [MIT](LICENSE). Copyright (c) 2026 Tõnis Markus.

Programs and model weights the game downloads keep their own licenses. Those are listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). They are not part of this MIT grant, and the weights are not in this repository.
