# gsplat_mojo

3D Gaussian Splatting in [Mojo](https://www.modular.com/mojo). The goal is to
**train and render splats on any GPU from one codebase**: posed images in,
`.ply` out, in pure Mojo, with no CUDA, Python or PyTorch to install.

**Status: early.** One command trains a splat from photos and another renders
it. So far this has only run on NVIDIA, and training is slower than with CUDA
libraries. See the [roadmap](ROADMAP.md).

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
pixi run train path/to/scene --output splat.ply
pixi run render splat.ply --scene path/to/scene   # one PNG per photo, in renders/
```

A scene is a folder with your photos in `images/` and their camera poses in
`sparse/0/`, as written by [COLMAP](https://colmap.github.io)'s
`image_undistorter`. The Mip-NeRF 360 and Tanks and Temples scenes are
published in this form. Photos can be PNG or baseline JPEG, the usual kind;
progressive JPEG is not supported yet.

`splat.ply` is in the format of the original 3DGS trainer, which splat viewers
and editors open. Both commands list their options with `--help`. The most
useful ones:

| | |
|---|---|
| `train --steps 7000` | A good first look, in a fraction of the time |
| `train --test-every 0` | Train on every photo; by default every 8th is kept to measure quality on |
| `train --max-gaussians 1000000` | For less memory and time, at some loss of detail |
| `render splat.ply --eye 0,-1,-5 --target 0,0,0` | One view from anywhere, for any 3DGS `.ply` |

No scene at hand? `pixi run test-ply` makes a 300k-gaussian `sample_scene.ply`
in the folder above, which `pixi run render ../sample_scene.ply` can show.

## How it works

```text
load PLY -> spherical harmonics -> project and count -> prefix sum
         -> emit (tile, depth) keys -> radix sort -> tile offsets -> rasterize

image gradient -> rasterize backward -> project backward
               -> spherical harmonics backward -> Adam
```

| Path | Contents |
|---|---|
| `gsplat/train.mojo`, `gsplat/render.mojo` | The two commands |
| `gsplat/gsplat_kernels/` | The Mojo package: files, renderer, gradients, losses, optimizer, trainer |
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

The training code follows PyTorch's names and structure. There is no autograd:
each loss also writes its gradient, and `model.backward` carries it on. This is
one step, from `Trainer.train_step` in `gsplat_kernels/trainer.mojo`:

```mojo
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

The strategy adds gaussians where detail is missing and removes useless ones, as
in the original paper and gsplat's strategy of the same name. By default it
stops adding when GPU memory would run out.

On the Mip-NeRF 360 garden scene, at the paper's image size (1297x840) and on
the 24 photos held out:

| | Gaussians | PSNR | SSIM | Time |
|---|---|---|---|---|
| `pixi run train`, 7,000 steps | 3.53M | 26.43 dB | 0.835 | 12 min |
| [Original paper](https://arxiv.org/abs/2308.04079), 7,000 steps | | 26.25 dB | 0.836 | |
| `pixi run train`, 30,000 steps | 3.55M | 27.45 dB | 0.867 | 80 min |
| Original paper, 30,000 steps | | 27.41 dB | 0.868 | |

Times are on an RTX 2000 Ada laptop GPU with 8 GB, which limited the number of
gaussians. At half that size (648x420) and 7,000 steps, gsplat 1.6.0 with
PyTorch and the same settings reaches 28.49 dB and this project 28.40 dB. It is
slower than gsplat; making it faster is next.

## Checks

Each program compares the GPU with an independent reference and exits non-zero
on a mismatch. Run from `gsplat/`:

```bash
pixi run test-colmap      # COLMAP scene and first gaussians: known values
pixi run test-forward     # rasterizer: closed form, float64 reference, hard cases
pixi run test-gradients   # backward pass: finite differences in float64
pixi run test-images      # JPEG and PNG: libjpeg-turbo and libpng; no GPU
pixi run test-intersect   # binning and depth order: serial reference
pixi run test-loss        # L1, SSIM and PSNR: float64 reference, PyTorch values
pixi run test-optimizer   # Adam: PyTorch values; loss gradient; a small training run
pixi run test-ply         # PLY files, and every pixel against a float64 reference
pixi run test-primitives  # prefix sum and radix sort: serial host versions
pixi run test-sh          # spherical harmonics and gradient: closed-form basis
pixi run test-sizes       # image sizes: float64 reference; cameras; 1.5M gaussians
pixi run test-strategy    # adding and removing gaussians: serial version; training
pixi run test-train       # from photos to a saved splat, on a small scene
pixi run mojo format gsplat_kernels tests *.mojo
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
