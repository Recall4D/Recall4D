# Running Recall4D on another backbone

Recall4D does not change the backbone and trains nothing. Running it on a new model takes one adapter class.
There are two kinds of adapter, depending on what the model predicts:

- **3D-query backbones**, like Point4D: the model encodes a window of frames once and then answers queries of
  the form "this 3D point at frame s, where is it at frame t?". Example: `recall4d/backbones/point4d.py`.
- **Dense backbones**, like 4RC: for a reference frame of a window, the model predicts where every reference
  pixel is at every frame of the window. Example: `recall4d/backbones/fourrc.py` (about 100 lines).

## 3D-query backbones

Implement the interface described in `recall4d.tracker.QueryBackbone`, then run the adapter with
`recall4d.track`. "Window coordinates" are the camera frame of a window's first frame.

| member | meaning |
|---|---|
| `image_hw` | attribute: `(h, w)` of the images the model sees; queries are given in these pixels |
| `encode(images, frames) -> window` | encode the frames with global indices `frames`. The returned object has `.frames`, `.L`, `.H`, `.W`, `.K` `(L, 3, 3)`, `.scale`, and `.T0f(f)`, the 4x4 transform from camera `f` to window coordinates |
| `release(window)` | free it |
| `lift(window, f, uv) -> (n, 3)` | pixels of local frame `f` to window coordinates, with the predicted depth |
| `align(prev, nxt, ell, n, masks_prev, masks_next) -> (c, R, t)` | Sim(3) from `prev`'s to `nxt`'s window coordinates, estimated on the `n` frames they share; pixels with a mask id other than 0 are left out |
| `descriptors(window, f, uv) -> (n, D)` | appearance descriptors of pixels, extracted once at frame 0 |
| `decode(window, x0, s, desc, targets=None) -> {"pos": (Lt, n, 3)}` | points `x0` at local frame `s` to their positions at every later frame of the window, or at the frames in `targets` |
| `track_chained(images, uv, chunk, overlap) -> (T, n, 3)` | the model's own long-video tracker, used with `--no_recall` |

## Dense backbones

Subclass `recall4d.dense.DenseBackbone`, implement three methods, and run the adapter with
`recall4d.track_dense`.

**`prepare(images) -> geo`**
`images` is `(T, H0, W0, 3)` uint8. Run the model's own preprocessing (resize, crop, normalisation) once
and keep the result. Return how original pixels map to model-input pixels:

```python
{"sx": ..., "sy": ..., "left": ..., "top": ..., "w": ..., "h": ...}
# u_in = (u + 0.5) * sx - 0.5 - left      v_in = (v + 0.5) * sy - 0.5 - top      input size w x h
```

**`passes(refs, frames) -> (list of pass dicts, number of forward passes)`**
`frames` are the global indices of one window; `refs` the reference frames to decode (all inside the
window). Return one dict per reference, numpy float64, in the pass's own world frame (any Sim(3) of the
true one; passes are aligned to each other on the overlap pointmaps):

| key | shape | meaning |
|---|---|---|
| `ref_pts` | `(h, w, 3)` | pointmap of the reference frame |
| `flow` | `(L, h, w, 3)` | displacement of every reference pixel at each window frame: position at frame `j` is `ref_pts + flow[j]` |
| `pts` | `(L, h, w, 3)` | each frame's own pointmap |
| `depth` | `(L, h, w)` | each frame's depth (z in its camera) |
| `R`, `c` | `(L, 3, 3)`, `(L, 3)` | camera-to-world rotation and centre of each frame |
| `K` | `(L, 3, 3)` | pinhole intrinsics at the input resolution |
| `R_ref`, `c_ref` | `(3, 3)`, `(3,)` | the reference frame's camera |

If the model decodes several reference frames in one forward pass (4RC does), do so and return `1` as the
number of passes; otherwise run one pass per reference.

**`release()`**: free what `prepare` kept.

`recall4d.dense.chain` is the plain chained tracker, where every point is re-queried in every window.
`recall4d.dense.recall` is Recall4D: it keeps one persistent estimate per static point, updated only at
keyframes where the estimate projects into the predicted camera and the predicted depth agrees, and it chains
only a few anchors per moving object and skins the object's other points to them. Both read nothing but the
dictionary above, so they work unchanged for any backbone that fills it.

## Registering the adapter

Add one line to `ADAPTERS` in `recall4d/backbones/__init__.py`: the adapter's module and class, its kind
(`"query"` or `"dense"`), and the backbone's repository.
`scripts/demo.py` and `scripts/eval.py` then accept it as `--backbone <name>` once the name is also added to
their `--backbone` choices.

## Checking an adapter

Run `scripts/demo.py` with and without `--no_recall` on a video where the camera leaves part of the scene and
returns: with Recall4D the static points should come back where they were.
