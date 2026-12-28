# gsplat_mojo

3D Gaussian Splatting in [Mojo](https://www.modular.com/mojo). The goal is to
**train and render splats on any GPU from one codebase**: posed images in,
`.ply` out, in pure Mojo, with no CUDA, Python or PyTorch to install.

**Status: early.** Rendering and training from photos work, but there is no
ready-made command for training yet, and trained scenes cannot be saved. See the
[roadmap](ROADMAP.md).

![A torus knot over a checkered floor, 300k gaussians](assets/render_preview.png)

## Hardware

| GPU | Status |
|---|---|
| NVIDIA (Linux) | Runs; all checks pass on an RTX 2000 Ada |
| AMD (Linux) | Kernels compile for CDNA3, RDNA3 and RDNA4; **not yet run on a device** |
| Apple silicon | Kernels compile for Metal (M4); **not yet run on a Mac** |

If you have an AMD GPU or a Mac, running the checks below and opening an issue
with the output is the most useful contribution right now.

## Quick start

Needs a supported GPU and [pixi](https://pixi.sh), which installs Mojo for you.

```bash
git clone https://github.com/sandeepnmenon/gsplat_mojo.git
cd gsplat_mojo/gsplat
pixi run render-ply   # generates a 300k-gaussian PLY and renders it to render.ppm
```

## How it works

```text
load PLY -> spherical harmonics -> project and count -> prefix sum
         -> emit (tile, depth) keys -> radix sort -> tile offsets -> rasterize

image gradient -> rasterize backward -> project backward
               -> spherical harmonics backward -> Adam
```

| Path | Contents |
|---|---|
| `gsplat/gsplat_kernels/` | The Mojo package: loaders, renderer, gradients, losses, optimizer |
| `gsplat/tests/` | Self-checking programs, one per stage |

`render()` and `render_backward()` in `gsplat_kernels/render.mojo` are the
entry points. They take any image size and any number of gaussians and cameras,
up to GPU memory and 2^31 gaussian-tile intersections.

Shading is the standard one (EWA splatting): each gaussian is projected once to
a 2D ellipse, and its opacity falls off with distance from the centre. It
follows gsplat's conventions, so existing `.ply` files render the way they were
trained. On the 6.1M-gaussian Mip-NeRF 360 bicycle scene, three 1237x822 views
match gsplat 1.6.0 with a mean error of about 1e-6 and a maximum of 0.0042, on
a 0 to 1 scale.

Gradients of position, rotation, scale, opacity and colour are checked against
finite differences of a separate float64 renderer, and agree to a few parts in
a million of the largest. On the same bicycle views they also match gsplat's:
the median gaussian differs by less than 0.01%.

### Training

A scene comes from [COLMAP](https://colmap.github.io): undistorted photos
and a `sparse/0` folder, which is also how the Mip-NeRF 360 and Tanks and
Temples scenes are published. The training code follows PyTorch's names and
structure. There is no autograd: each loss also writes its gradient, and
`model.backward` carries it on.

```mojo
var scene = load_colmap("garden", images="images_8")
var model = GaussianModel.from_points(
    ctx, scene.points.positions, scene.points.colors
)
var strategy = DefaultStrategy(ctx, model, scene.extent())

# One step, on view i:
var cameras = scene.views[i].cameras(ctx)
var target = scene.views[i].target(ctx)
var shape = cameras.image_shape()
optimizer.zero_grad()
var output = model.render(ctx, cameras)
var loss = image_loss(
    ctx,
    TileTensor(output.image.data, shape),
    TileTensor(target, shape),
    TileTensor(output.image.grad, shape),
)
model.backward(ctx, output)
optimizer.step(ctx)
strategy.step_post_backward(ctx, model, optimizer, step, output)
```

`tests/train_test.mojo` is a complete example on a small synthetic scene.

The strategy adds gaussians where detail is missing and removes useless ones, as
in the original paper and gsplat's strategy of the same name. On the Mip-NeRF
360 garden scene at 648x420, after 7,000 steps and on 24 photos held out:

| | Gaussians | PSNR |
|---|---|---|
| Number of gaussians fixed | 139k | 26.86 dB |
| With `DefaultStrategy` | 2.10M | 28.40 dB |
| gsplat 1.6.0 and PyTorch, same settings | 2.12M | 28.49 dB |

Photos can be PNG or baseline JPEG, the usual kind. Progressive JPEG is not
supported yet.

## Checks

Each program compares the GPU with an independent reference and exits non-zero
on a mismatch. Run from `gsplat/`:

```bash
pixi run colmap       # COLMAP scene and first gaussians: known values
pixi run forward      # rasterizer: closed form, float64 reference, hard cases
pixi run gradients    # backward pass: finite differences in float64
pixi run images       # JPEG and PNG decoders: libjpeg-turbo and libpng; no GPU
pixi run intersect    # binning and depth order: serial reference
pixi run loss         # L1 and SSIM: float64 reference, PyTorch values
pixi run primitives   # prefix sum and radix sort: serial host versions
pixi run sizes        # image sizes: float64 reference; cameras; 1.5M gaussians
pixi run sh           # spherical harmonics and gradient: closed-form basis
pixi run strategy     # adding and removing gaussians: serial version; training
pixi run train        # Adam: PyTorch values; loss gradient; a small training run
pixi run render-ply   # PLY loader, and every pixel against a float64 reference
pixi run mojo format gsplat_kernels tests
```

## Related projects

- [gsplat](https://github.com/nerfstudio-project/gsplat): the CUDA + PyTorch
  library this project is checked against during development.
- [mojosplat](https://github.com/bertaveira/mojosplat): another Mojo
  implementation, with training.
- [Brush](https://github.com/ArthurBrussee/brush): cross-platform training in
  Rust and WebGPU.

## License

[MIT](LICENSE). The sample scene is generated by this project.
