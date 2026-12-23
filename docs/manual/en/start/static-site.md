---
id: start/static-site
title: The online version and the full version
summary: The online version is a website with no server: it builds and checks networks right in the browser and trains them in your Google Colab. The full version from GitHub also trains on your computer.
group: start
order: 50
keywords: online version, website, no server, static site, full version, GitHub, install, Colab, self-hosted, онлайн-версия, сайт без сервера, полная версия, установка
kind: guide
---

## Two versions of one editor

ML Constructor comes in two forms. The editor is the same in both; what differs is what stands behind it.

**The online version** is a website with no server of its own. Everything you need to build and check a network, the browser works out by itself: shapes, parameter counts, problems and their fixes, the connection inspector, the architecture library, opening project files. Networks cannot be trained on this site. Instead, the editor prepares a task file, and a notebook in your own Google Colab trains it, on a Google graphics card.

**The full version** is the same editor page plus a Python server with PyTorch that you run on your own computer. The server trains networks on the processor or a graphics card, runs them once, gives you their code, loads saved weights, and drives growing networks and hybrids. The source code is on GitHub: [github.com/chaboss-work/ml-constructor](https://github.com/chaboss-work/ml-constructor).

## How to tell which one you have

Look at the header:

- **The online version.** Where the Growing network and Hybrids buttons would be, there is a "GitHub" link with the tooltip "The online version: networks train in your own Google Colab. The full version, which also trains on your own computer, is on GitHub." There are no Run once and Train buttons; the main button is **Train in Colab**.
- **The full version.** There are Growing network, Hybrids, Run once and Train buttons, and a small Colab button next to them.

## What each one does

| What | Online version | Full version |
|---|---|---|
| Build: every layer's shape and parameters | yes, in the browser | yes, on the server |
| Problems and one-click fixes | yes | yes |
| The architecture library, flagships in their real size | yes | yes |
| Your own layers and blocks | yes | yes |
| Save a project in the browser, download and open a `.mlc.json` file | yes | yes |
| Projects on the server | no | yes, if the server allows them |
| Run once on random inputs | no | yes |
| Train | only in Colab | here and in Colab |
| Choose the device: processor or graphics card | no | yes, if the server has a CUDA graphics card |
| Export .py and Load weights | no | yes |
| The Growing network and Hybrids windows | no | yes |
| Training text from a file | `.txt` and `.md` only | PDF and DOCX too |
| A built-in dataset's rows in the Data window | no | yes |

If something in the online version does reach for the server, the editor answers: "This needs the ML Constructor server: on this site networks are trained in Google Colab (the Colab button), or install ML Constructor from GitHub and run it on your computer."

## How to train a network in Colab

This is how the online version trains networks. The full version has this way too; there the button is called Colab ([more about Colab](train/colab)).

1. Build the network and choose the data in the right panel's Training section.
2. Press **Train in Colab**. First the editor checks the data just as it does before ordinary training. For example, if "Your data" is chosen and the table is empty, it saves nothing and says what is missing.
3. The browser downloads the task file `<project name>.colab.json` and opens the ML Constructor notebook in Google Colab, in a new tab. If the browser kept the new tab closed, the editor shows the notebook's link in words.
4. In Colab choose Runtime → Run all, then Run anyway.
5. When Choose files appears, pick the task file you downloaded.
6. The notebook trains the network. It shows the charts and the final test, downloads the weights as a `.weights.pt` file, and leaves the PyTorch code (`.py`) in Colab's file panel.

The notes with these steps stay on the editor's screen until you close them.

## How to install the full version

The full version runs on your own computer. It needs Python 3.12 and Node 18 or newer. The detailed instructions are in the README on GitHub. In short:

1. Get the source code from GitHub.
2. In the `backend` folder, install the Python packages and PyTorch and start the server: it listens on port 8050.
3. In the `frontend` folder, install the packages and start the editor: it opens at `http://localhost:4200`.
4. On Windows, the `run-dev.ps1` script in the project's root starts both.

By default PyTorch is installed in its processor build. To train on a graphics card you need a PyTorch build with CUDA. Then a Device choice appears in the Training section ([device](train/device)).

The licence is PolyForm Noncommercial 1.0.0: the code may be used for non-commercial purposes only.

## How the online version works

The server code that works out shapes, finds problems, offers fixes, picks the changes on connections and opens project files has been carried over from Python to TypeScript and runs right in the browser. The catalogues of layers and datasets, the architecture library and the server's Russian texts are written in advance into files the site loads along with the page. So while you build and check a network, the browser asks no server about anything.

The port was checked on 507 cases: the library, every layer on five shapes, broken graphs in both languages, problems, fixes and connections. On each of them the online version answers just as the server does. It was also checked on 72 project files: old formats, damaged ones, ones with your own layers.

The Colab task file is the network and its training settings exactly as the Train button would send them to the server, plus the project's name and the editor's language. If you train on your own data, it goes into the file too: the table, the text or the candles. Switched-off layers stay out of the task.

## Limits

- **The online version does not train in the browser.** Only through Colab.
- **In Colab the network trains from scratch.** Loaded weights and checkpoints are kept by the full version's server that took them, and the Colab notebook does not have them.
- **A graphics card in Colab, if Colab gives one.** The notebook uses a graphics card when there is one, and the processor otherwise.
- **Big networks and networks that cannot train do not go to Colab.** For a network over 25 million parameters, and for one that cannot be trained here, the Train in Colab button is inactive.
- **Weights from Colab load back only in the full version.** The note after Train in Colab suggests the Load weights button, but the online version does not have it.
- **The online version checks project files more gently than the server.** A file damaged by hand may be refused there in other words than the server would use.
