---
id: layer/TriplaneSample
title: Triplane sample — features at any 3-D point
summary: Projects every point (x, y, z) onto the triplane's three planes, reads the features smoothly in three places and joins them: planes (3, C, H, W) and points (N, 3) give (N, 3·C).
group: layer/3d
order: 40
keywords: triplane sample, TripoSR, 3D, triplane, points, grid_sample, bilinear interpolation, bilinear, NeRF, density, colour, чтение триплана, TriplaneSample
---

## What it is

Triplane sample answers the question "what are the features of the point (x, y, z)?". A triplane is three planes at right angles, xy, xz and yz, divided into cells, with a feature vector in every cell (more in [Triplane tokens](layer/TriplaneTokens)). The layer projects a point onto all three planes, like a shadow cast on the floor and on two walls: on the xy plane it lands at (x, y), on xz at (x, z), on yz at (y, z).

In each of the three places the layer reads the features, smoothly mixing the four nearest cells, and joins the three sets into one vector. So the planes (3, C, H, W) and N points give a table (N, 3·C): one row per point.

The layer has no parameters of its own. It is usually followed by a small network that uses these features to tell what is at the point. For example, an MLP: a few [Linear](layer/Linear) layers with activation functions between them. In TripoSR that network gives the density (how much matter fills the point) and the colour.

## Why you need it

- **Finding out something about any point in space.** This is how picture-to-3D models such as TripoSR work: the transformer fills in the triplane, and this layer with the small network after it gives the density and colour at any point. From them the object can then be drawn or its surface built. The editor does neither drawing nor surface building; that is done outside it.
- **Any number of points, anywhere.** The number of points N can be anything, and the points need not lie on a grid. No parameter depends on N: in the editor N is set by the input's shape, and after export to PyTorch this layer takes any number of points.
- **Smoothness.** Features are mixed smoothly between cells, so neighbouring points get similar features instead of jumping from cell to cell.

When you do not need it:

- There are no 3-D planes, and you need to predict a number from a point's coordinates. Then an MLP of [Linear](layer/Linear) layers applied to every point separately, straight to the coordinates (x, y, z), is enough.
- The planes are still in token form (3·s², C). Put a [Triplane upsample](layer/TriplaneUpsample) first: this layer reads only planes (3, C, H, W).

## How to use it

1. Find **Triplane sample** in the palette, in the "3D" family, or type its name into the search box.
2. Draw the **first** connection from the planes: from a [Triplane upsample](layer/TriplaneUpsample) or from an Input of shape (3, C, H, W). This is the `triplane` input.
3. Draw the **second** from the points: an Input of shape (N, 3). This is the `points` input. A new connection always goes last, so if the order is mixed up, delete both connections and draw them again.
4. Set "Scene radius".
5. Then add a network that reads the points' features, for example a [Linear](layer/Linear) applied to every point separately and a [SiLU](layer/SiLU). Turn on "Any shape" on the Output.
6. Press **Build**. The right panel shows the output's shape (N, 3·C) and the number of parameters.

### Scene radius (radius) {#radius}

How much of space the planes cover. 0.87 by default, as in TripoSR, at least 0.

- The planes cover the cube from −radius to +radius along every axis. The point (radius, radius, radius) lands in the very corner.
- Before reading, the points' coordinates are divided by the radius.
- Points outside the cube read zeros. How exactly the features fade at the edge is described under "How it works".
- Tip: take a radius a little larger than the object's farthest point. If the points lie in the cube from −1 to 1, set 1.
- Do not set zero: the coordinates are divided by the radius, and the editor lets that value through.

## Limits

- **Exactly two inputs, in the order `triplane` → `points`.** The editor will not let you draw a third connection. If only one is connected, the build stops with the hint "Connect them in this order: triplane → points".
- **The planes have four axes (3, C, H, W), and the first is exactly 3.** With another number of planes the build stops: "its input “triplane” must hold 3 planes, got 2". The planes need not be square: H and W may differ.
- **The points are (N, 3), with any N.** If there are not three coordinates, the build stops: "each point needs 3 coordinates (x, y, z), got 2".
- **The output is (N, 3·C).** First the C features from the xy plane, then the C from xz, then the C from yz.
- **No parameters.** But the output holds N·3·C numbers per example: for 4,096 points and 40 features that is 4,096 rows of 120 numbers.
- **A radius of 0 makes no sense**; see [scene radius](#radius).
- **There is nothing to train a 3-D network on here.** None of the datasets holds 3-D objects, and training here does not accept a network with two inputs. You can build it, [run it once](train/run-once) and [export it to PyTorch](train/export). In "Run once" the points are random, drawn from a normal distribution, and a good share of them falls outside the radius 0.87, so there will be many zeros among the output's numbers.

## How it works

Notation: the planes P have shape (3, C, H, W), where P[0] is the xy plane, P[1] is xz and P[2] is yz; the points have shape (N, 3); r is the scene radius.

**Steps.**

1. The coordinates are divided by the radius: u = x / r, v = y / r, w = z / r. The cube from −r to r becomes the cube from −1 to 1.
2. Each point gives three pairs: (u, v) for the xy plane, (u, w) for xz and (v, w) for yz. The first number of a pair runs across the plane's width W (it picks the column), the second along its height H (it picks the row).
3. The pair becomes a place on the plane, measured in cells: column ((u + 1) · W − 1) / 2, row ((v + 1) · H − 1) / 2. Here 0 is the centre of the first cell. So −1 is the outer edge of the first cell, and +1 the outer edge of the last.
4. The features at that place are mixed from the four nearest cell centres — this is bilinear interpolation, with the formula below.
5. Cells beyond the edge of the plane count as zeros. So from the centre of the outermost cell towards the edge the features fade: right at the edge half is left, and half a cell beyond the edge, nothing.
6. The three sets are joined: [F_xy, F_xz, F_yz] — 3·C numbers per point.

> F = (1 − α)(1 − β) · P[i, j] + α(1 − β) · P[i, j + 1] + (1 − α)β · P[i + 1, j] + αβ · P[i + 1, j + 1], where i and j are the whole parts of the row and column, and β and α their fractional parts.

The closer the point is to a cell's centre, the bigger that cell's weight. Exactly at the centre only that cell's vector is left.

**Shapes.** Planes (3, C, H, W) and points (N, 3) → three tables (N, C) → output (N, 3·C). The batch size (how many examples the network handles in one step) sits in front and does not change.

**Parameters.** None.

**Training.** The gradient arrives at the planes' cells: each of the four cells gets its share of the error with the same weight it was read with. Cells that had no point near them in this batch get no gradient. Through the planes the error goes further back — to the [Triplane upsample](layer/TriplaneUpsample) and the transformer.

**What the editor does.**

- It checks that exactly two inputs are connected, that the planes are (3, C, H, W) and the points (N, 3).
- It works out the output's shape (N, 3·C). The layer has no parameters.
- When exporting to PyTorch, the layer becomes the line `TriplaneSample(radius=…)`, and the class itself is copied into the model file. Inside is PyTorch's standard function `F.grid_sample`, with bilinear mixing, zeros beyond the edge and `align_corners=False`.

```python
class TriplaneSample(nn.Module):
    def __init__(self, radius=0.87):
        super().__init__()
        self.radius = float(radius)

    def forward(self, planes, points):              # planes: (B, 3, C, H, W), points: (B, N, 3)
        b, n_planes, c, h, w = planes.shape
        p = points / self.radius
        coords = torch.stack([p[..., [0, 1]], p[..., [0, 2]], p[..., [1, 2]]], dim=1)   # xy, xz, yz
        feats = F.grid_sample(planes.reshape(b * n_planes, c, h, w), coords.reshape(b * n_planes, 1, -1, 2),
                              mode="bilinear", padding_mode="zeros", align_corners=False)
        return feats.reshape(b, n_planes, c, -1).permute(0, 3, 1, 2).reshape(b, -1, n_planes * c)  # (B, N, 3·C)
```

## Examples

### Simple example: reading the planes at 100 points {#example-simple}

The planes and the points come in as two inputs: three 8 × 8 planes of 4 features, and 100 points. Out come 12 numbers per point: 4 from the xy plane, 4 from xz and 4 from yz.

```mlc-graph
{
  "nodes": [
    {"id": "planes", "type": "Input", "params": {"shape": [3, 4, 8, 8], "name": "planes"}},
    {"id": "points", "type": "Input", "params": {"shape": [100, 3], "name": "points"}},
    {"id": "sample", "type": "TriplaneSample", "params": {"radius": 0.87}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["planes", "sample"], ["points", "sample"], ["sample", "out"]],
  "expect": {"params": 0, "out": [100, 12], "shapes": {"sample": [100, 12]}}
}
```

There are no parameters. Press "Run once": the network gets random planes and random points and shows an output of shape (100, 12), its mean, spread and first numbers. The first eight numbers are the first point's 4 features from the xy plane and 4 from xz. If the point went far beyond the radius, they are zeros.

### Advanced example: the TripoSR decoder at real size {#example-advanced}

This is the second half of TripoSR with the real shapes. The planes are three of 64 × 64 cells with 40 features, as the real model's [Triplane upsample](layer/TriplaneUpsample) gives them. Here they come in as an input, so the decoder can be seen on its own. The layer reads them at 4,096 points and gives each 120 features. Then comes an MLP of ten [Linear](layer/Linear) layers applied to every point separately. The first nine have 64 outputs each, and each is followed by a [SiLU](layer/SiLU) — the smooth activation function SiLU(x) = x · sigmoid(x). Eight of these "Linear + SiLU" pairs are repeated by a [Repeat block](layer/Repeat). The last Linear gives 4 numbers per point: the density and the three parts of the colour.

```mlc-graph
{
  "nodes": [
    {"id": "planes", "type": "Input", "params": {"shape": [3, 40, 64, 64], "name": "planes"}},
    {"id": "points", "type": "Input", "params": {"shape": [4096, 3], "name": "points"}},
    {"id": "sample", "type": "TriplaneSample", "params": {"radius": 0.87}},
    {"id": "mlp_in", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "mlp_act", "type": "SiLU", "params": {}},
    {"id": "mlp_hidden", "type": "Repeat", "params": {"repeat": 8, "layers": [{"type": "Linear", "params": {"out_features": 64, "per_token": true}}, {"type": "SiLU", "params": {}}]}},
    {"id": "density_rgb", "type": "Linear", "params": {"out_features": 4, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["planes", "sample"], ["points", "sample"], ["sample", "mlp_in"], ["mlp_in", "mlp_act"], ["mlp_act", "mlp_hidden"], ["mlp_hidden", "density_rgb"], ["density_rgb", "out"]],
  "expect": {"params": 41284, "out": [4096, 4], "shapes": {"sample": [4096, 120], "mlp_in": [4096, 64], "density_rgb": [4096, 4]}}
}
```

The decoder is tiny: 41,284 parameters (120 · 64 + 64 = 7,744 in the first Linear, 8 · (64 · 64 + 64) = 33,280 in the repeated ones and 64 · 4 + 4 = 260 in the last). The whole of TripoSR has 418,685,036. Everything the model knows about the object lives in the planes, and the MLP only translates a point's features into density and colour. In the real model the planes come from the transformer, as in the advanced example of [Triplane transformer](layer/TriplaneTransformer#example-advanced). A network with two inputs is not trained here, but "Run once" works: the output is a 4,096 × 4 table.
