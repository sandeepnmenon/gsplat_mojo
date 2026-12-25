# gsplat_mojo

3D Gaussian Splatting in [Mojo](https://www.modular.com/mojo). The goal is to
**train and render splats on any GPU from one codebase**: posed images in,
`.ply` out, with no CUDA code.

**Status: early.** Rendering works; training is not written yet. See the
[roadmap](ROADMAP.md).

![Christmas tree render, 329k gaussians](assets/render_preview.png)

## Hardware

| GPU | Status |
|---|---|
| NVIDIA (Linux) | Runs; all checks pass on an RTX 2000 Ada |
| AMD (Linux) | Kernels compile for CDNA3, RDNA3 and RDNA4; **not yet run on a device** |
| Apple silicon | Not yet tried on a Mac |

If you have an AMD GPU or a Mac, running the checks below and opening an issue
with the output is the most useful contribution right now.

## Quick start

Needs a supported GPU and [pixi](https://pixi.sh), which installs Mojo for you.

```bash
git clone https://github.com/sandeepnmenon/gsplat_mojo.git
cd gsplat_mojo/gsplat
pixi run render-ply   # renders assets/christmas_tree.ply to render.ppm
```

## How it works

```text
load PLY -> spherical harmonics -> project and count -> prefix sum
         -> emit (tile, depth) keys -> radix sort -> tile offsets -> rasterize
```

| Path | Contents |
|---|---|
| `gsplat/gsplat_kernels/` | The Mojo package: loader, binning, sort, rasterizer |
| `gsplat/tests/` | Self-checking programs, one per stage |
| `src/gsplat_mojo/` | Experimental PyTorch binding (CUDA only, inference only) |

Current limits: 1024x768 output, one camera, at most 400,000 gaussians. Pixels
are shaded by ray/gaussian intersection rather than the usual 2D (EWA)
projection, so images do not exactly match other 3DGS renderers. The first
roadmap item removes all of these.

## Checks

Each program compares the GPU with an independent reference and exits non-zero
on a mismatch. Run from `gsplat/`:

```bash
pixi run forward      # rasterizer: closed form, scalar reference, real binning
pixi run intersect    # binning and radix sort: serial reference, bitonic sort
pixi run sh           # spherical harmonics: closed-form basis
pixi run render-ply   # real scene: float64 reference on 4,096 sampled pixels
pixi run mojo format gsplat_kernels tests
```

For the PyTorch binding, run from the repository root:

```bash
uv run --extra test pytest
uv run python driver.py
```

## Related projects

- [gsplat](https://github.com/nerfstudio-project/gsplat): the CUDA + PyTorch
  library whose conventions this project follows.
- [mojosplat](https://github.com/bertaveira/mojosplat): another Mojo
  implementation, with training.
- [Brush](https://github.com/ArthurBrussee/brush): cross-platform training in
  Rust and WebGPU.

## License

Code is [MIT](LICENSE). The origin and license of `assets/christmas_tree.ply`,
and so of the preview rendered from it, are not recorded; do not assume MIT
covers them.
