---
id: canvas/shortcuts
title: Keyboard shortcuts
summary: Every key combination of the editor and the mouse actions: editing, selecting, layers, the view and saving, and when they work and when they do not.
group: canvas
order: 50
keywords: keyboard shortcuts, hotkeys, keys, cheat sheet, undo, redo, Ctrl+Z, Ctrl+S, mouse, горячие клавиши, клавиатура, сочетания, шпаргалка, отменить
examples: none
---

## What it is

The key combinations the editor understands, and the mouse actions. The "Keyboard and mouse" cheat sheet opens with the ? key (Shift+/) or the "Keyboard shortcuts (?)" button on the view bar, top right of the canvas.

On a Mac, press ⌘ instead of Ctrl.

## Why you need it

A network comes together faster when you do not reach for the menu: copy a piece, undo an edit that went wrong, arrange the graph, find a layer. Ctrl+Z also saves you from an accidental delete.

## How to use it

**Edit**

| Keys | What it does |
|---|---|
| Ctrl+Z | Undo |
| Ctrl+Shift+Z or Ctrl+Y | Redo |
| Ctrl+C | Copy the selected nodes |
| Ctrl+X | Cut the selected nodes |
| Ctrl+V | Paste |
| Ctrl+D | Duplicate the selected nodes |
| Delete or Backspace | Delete the selection: nodes or a connection |

**Select**

| Keys | What it does |
|---|---|
| Ctrl+A | Select everything |
| Esc | Clear the selection, close a menu |
| ← → ↑ ↓ | Move the selection by one grid cell (22 pixels); with Shift, by 1 pixel |

**Layers**

| Keys | What it does |
|---|---|
| Ctrl+G | Wrap the chosen chain in a Repeat block ([Repeat](layer/Repeat)) |
| Ctrl+B | Switch a layer off or on: its input passes straight through |

**View**

| Keys | What it does |
|---|---|
| F | Fit the graph to the screen |
| L | Arrange the graph neatly |
| + | Zoom in |
| − | Zoom out |
| Ctrl+F or / | Find a layer on the canvas |
| ? (Shift+/) | These shortcuts |

**Project**

| Keys | What it does |
|---|---|
| Ctrl+S | Save the project ([projects](canvas/projects)) |

**Mouse**

| Action | How |
|---|---|
| Add a layer where you drop it | drag from the palette |
| Connect two layers | drag from a bottom port |
| Add to / remove from the selection | Shift+click (or Ctrl+click) |
| Select with a box | Shift+drag the canvas; with Ctrl+Shift the box adds to the selection |
| More actions | right-click: on a node, a connection or the empty canvas |
| Move around · zoom | drag the canvas · wheel |

More about working with nodes is in [layers on the canvas](canvas/nodes), about the view in [the canvas view](canvas/view).

## Limits

- **While you type in a field, only Ctrl+S and Esc work.** The other keys go to the field: Ctrl+Z undoes the typed text, Ctrl+C copies text, not nodes.
- **While a window is open**, whether Projects, Training data, Export · PyTorch, Hybrids or the cheat sheet itself, only Ctrl+S and Esc work too.
- **Copy, cut, move and wrap in a block** work only when something is selected. Delete removes the selected nodes or the selected connection, and does nothing without them.
- **Alt plays no part.** The editor does not catch combinations with Alt.
- **Ctrl and Shift must match exactly.** Ctrl+Shift+D, for example, is not Duplicate. The arrows are the exception: Shift only makes their step finer.
- **+ and − are keys of the main keyboard, without Shift.** "+" is the key with "=" and "+" on it. The number pad keys on the right do not change the zoom.
- **The history is the last 100 steps.** Opening a project, a template or a new project starts the history afresh: the earlier steps can no longer be undone.
- **Not everything is undone by Ctrl+Z.** The history remembers the nodes, the connections and the training settings. Ctrl+Z does not bring back changes to the project's name and description or to the data table, a layer deleted from My layers, or a project deleted from the list.

## How it works

**Keys are found by place, not by letter.** The editor looks at which physical key is pressed. That is why the combinations also work with another keyboard layout, a Russian one for example: Ctrl+Z is the key that types Я there, F is А, L is Д.

**Esc closes things one at a time.** One press, one action, in this order: the right-click menu, the cheat sheet, the search on the canvas, the Projects window, the Training data window, the Export · PyTorch window, a connection being made, the selection.

**What counts as a step of the history.**

- Deleting, pasting, connecting, switching off, wrapping in a block: one step each.
- Dragging nodes: one step, however many nodes move.
- Typing in a field and moving a slider merge into one step until you pause for 0.4 seconds.
- Arrange neatly: one step.
- Clear in the header asks nothing, but Ctrl+Z undoes it too, as the notice says: "The canvas is clear — Ctrl+Z brings everything back."

**Zooming from the keyboard.** + and − change the zoom 1.15 times per press, around the middle of the screen. The mouse wheel changes it 1.1 times, around the pointer.

**Ctrl+S** saves the project where the Save button does: into this browser or, if the project was opened from the server, to the server ([projects](canvas/projects)). The browser's own save dialog does not appear.
