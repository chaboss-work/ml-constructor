---
id: canvas/projects
title: Projects: save, open, the project file
summary: How the editor keeps a draft by itself, how to save a project in the browser, on the server or as a .mlc.json file, and how to open it again, here or on another computer.
group: canvas
order: 60
keywords: project, save, open, autosave, draft, project file, mlc.json, download, recent, server, copy, проект, сохранить, открыть, автосохранение, черновик, файл проекта, скачать
---

## What it is

A **project** is everything you put together in the editor: the network with the position of every node, the connection settings, the training settings, your data, the layers you saved to My layers in this project, a grown [growing network](window/growing) and the [Hybrids](window/hybrids) journal.

Your work is kept in three ways:

- **The draft**: the editor writes the current project into the browser by itself after every edit. Close the tab or reload the page, and the project comes back.
- **Saved projects**: the list in the Projects window. Usually in this browser, and in the full version on the server too.
- **A `.mlc.json` file**: the project as one file you can send to someone or open on another computer.

## Why you need it

- **Not to lose your work.** The draft saves you from a tab closed by accident.
- **To keep several networks.** There is one draft, but there can be many saved projects, as many as the browser's storage holds.
- **To move and share.** A `.mlc.json` file opens in any ML Constructor: the full version and the online version.

If what you need is the network's PyTorch code rather than an editor project, use [export](train/export), which the full version has.

## How to use it

**The header** shows the project's name and the save status. A click on the name opens the Projects window. Next to them are the buttons:

- **New**: an empty "Untitled" project with the default training settings;
- **Open**: the Projects window;
- **Save** (Ctrl+S): save the project where it lives: in this browser or, if it was opened from the server, on the server;
- **Clear**: take every node off the canvas. Ctrl+Z brings them back.

**The save status** next to the name:

| Status | What it means |
|---|---|
| draft · autosaved | a new project (empty, from a template or the example) with no edits; apart from the draft it is not saved anywhere |
| ● edited · autosaved | there are edits since the last save, or since the project was created or opened; the draft is written |
| ✓ saved in browser | the project is saved in this browser, with no edits since |
| ✓ saved on server | the same, on the server |
| ✓ file | the project was downloaded as a file or opened from one, with no edits since |
| ⚠ autosave off | the draft could not be written: the browser forbids storage, or the project does not fit in it. Keep your work with Download |

Point at the status: the tooltip says when the draft was last written.

**The Projects window.**

- **Name** and **Description** of the project: see below.
- **Save**: the same as the header button.
- **Save as copy**: save the project in this browser once more, as a separate entry, with " (copy)" added to its name. From then on you work on the copy, and the earlier entry stays as it was.
- **Download .mlc.json**: download the project as a file.
- **Save to server**: only in the full version, if the server keeps projects, and only for a project that is not on the server yet.
- **New project**: the same as the New button.
- **Open a file**: "Choose a .mlc.json file…", or drop the file straight onto the canvas.
- **Recent · saved in this browser**: a list with the name, the number of nodes and the date. A click opens the project; the cross ("Delete from this browser") deletes it after you confirm.
- **On the server**: the same kind of list for the server's projects, only in the full version. The cross is "Delete from the server".

If the canvas has nodes and unsaved edits, then before the project is replaced (when you open another one, start a new one, take a template or open an example from the manual) the editor asks: "«…» has unsaved changes. Replace it anyway? (Save first to keep them.)"

### Name (name) {#name}

What the project is called: in the header, in the Recent and On the server lists, and in the name of a downloaded file. Up to 120 characters. An empty name is saved as "Untitled".

The file name comes from the project's name: "My network" downloads as `My network.mlc.json`. Characters that file names forbid (`\ / : * ? " < > |`) become spaces, and the name is cut to 80 characters. If nothing of the name is left, the file is called `project.mlc.json`.

### Description (description) {#description}

An optional note: what this network is for, what you tried, what came of it. Up to 2,000 characters. It is kept in the project and in the file.

## Limits

- **One draft per browser.** It holds only the last project you had open. To keep several, save them with Save or as files. Two tabs of the editor write the same draft: after a reload, the one written last comes back.
- **The browser is not a safe store.** What is saved in the browser lives only there: another browser, a private window, or clearing the site's data, and it is gone. Download anything important as a file.
- **If the browser's storage is full,** Save answers: "Could not save: browser storage is full. Download the project as a file, or delete old projects." If the browser forbids storage altogether: "This browser does not allow storage here — use Download to keep a file."
- **A file is at most 5 MB.** Pasted data takes up almost all of that. The editor will not download a bigger project: "This project is over 5 MB and would not open again — trim the pasted rows first."
- **At most 2,000 nodes** in one project, and node ids must not repeat. Otherwise the file does not open.
- **A file from a newer version of the editor** does not open: the editor asks you to update.
- **Deleting cannot be undone.** If you delete the open project from the list, it stays on the canvas as an unsaved draft.
- **The server store** exists only in the full version, with at most 500 projects. The online version has no On the server section and no Save to server button ([the online version](start/static-site)).

## How it works

**What is in the file.** A `.mlc.json` file is JSON text marked `mlconstructor.project`, with the format's version number (now 3). It holds:

- the graph: the nodes with their type, settings, position on the canvas, and `"disabled": true` on the switched-off ones; the connections; the connection settings that differ from Auto;
- the training settings: the dataset, epochs, learning rate, batch size, number of samples and everything else;
- your data, as a table, if you added any ([your data](data/custom));
- your layers: the formulas and blocks you saved to My layers while working on this project ([your own block](canvas/block)). When the project is opened, they are added to this browser's My layers, replacing a layer with the same key (internal name);
- the growing network and the journal of the last Hybrids search, if there are any;
- the canvas view (pan and zoom) and the settings of the editor's windows;
- the name, the description, the creation date and the save date.

The trained network's weights are not part of the project. In the full version you download them separately with Save weights (a `.pt` file) and put them back with [Load weights](train/load-weights).

**The draft.** 0.7 seconds after an edit, the editor writes the whole project into the browser's storage. And once more when you hide or close the tab, so the last edits are not lost. The next time you open the editor, the draft comes back. On the very first visit, when there is no draft yet, the canvas has an example: Input → Flatten → Linear with 64 outputs → ReLU → Linear with 10 outputs → Output.

**Saved or edited.** The editor compares the project's fingerprint with the one from the last save. The dates and the canvas view are not part of the fingerprint: moving the canvas does not change the project. A moved node, though, is an edit.

**Saving in the browser.** Projects sit in the browser's storage, and the list is sorted by save date, newest first. Save updates the same entry; Save as copy makes a new one.

**Opening.** The file is checked and, if it is in an older format, upgraded to the current one. In the full version the server does that; in the online version, the browser itself. What can happen along the way:

- a file in an older format opens, and the notice says: "Opened «…» (upgraded from format N).";
- a layer this version of the editor does not have stays on the canvas, but the network will not build with it;
- a connection to a missing node, and the settings of a missing connection, are dropped;
- an unknown transform on a connection is set back to Auto;
- nodes without a position are laid out by themselves. That is how a bare graph opens too: JSON with just `nodes` and `edges`;
- if the project's dataset is not available here, the notice asks you to pick another.

The notice lists everything that had to be fixed, one line each. Opening a project starts the undo history afresh.

**The server.** In the full version the server keeps projects in the `backend/data/projects/` folder, each in a file of its own. The file name comes from the project's name in Latin letters: "Моя сеть" becomes `moya-set`, and a clash gives `moya-set-2` and so on. A file is first written whole into a temporary file, which then replaces the old one, so a crash never leaves a project half-written. The environment variable `MLC_SERVER_PROJECTS=0` turns the store off, and `MLC_PROJECTS_DIR` moves it to another folder.

## Examples

### Simple example: save and come back {#example-simple}

1. Build the network from [the first network](start/first-network).
2. Click the project's name in the header. In the Name field type `Digits MLP`, in Description "first network, MNIST".
3. Press **Save** (or Ctrl+S). The notice: "Saved «Digits MLP» in this browser." The header shows "✓ saved in browser".
4. Change the first Linear's "Out features" to 128. The status becomes "● edited · autosaved".
5. Press **New**. The editor asks whether it may replace the project with unsaved changes. Say yes.
6. Press **Open**: Recent has "Digits MLP" with its node count and date. Click it: the project opens as it was saved, with 64 outputs on the Linear. The change to 128 was never saved.

### Advanced example: two versions, and moving to another computer {#example-advanced}

You want to compare two versions of a network and show both to a colleague.

1. Open "Digits MLP" from the simple example.
2. In the Projects window press **Save as copy**. You are now working on the copy, "Digits MLP (copy)". Rename it to `Digits CNN` and press Save.
3. Rebuild the copy into a convolutional network, for example as in [data shapes](start/shapes), and save it. Recent now has two projects.
4. Open each one and press **Download .mlc.json**. You get the files `Digits MLP.mlc.json` and `Digits CNN.mlc.json`.
5. On the other computer, open the editor and press **Open** → "Choose a .mlc.json file…", or just drop the file onto the canvas. The network, its layout on the canvas, the training settings and your data come with the file, and the layers saved in the project are added to My layers on that computer.
6. To get the project into Recent on the new computer, press Save there. The file has no trained weights. To avoid training the network again, in the full version download them after training with Save weights and put them back on the new computer with [Load weights](train/load-weights).
