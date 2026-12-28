# Roadmap

Goal: one command trains a splat from posed images, and one command renders it,
on NVIDIA, AMD and Apple GPUs.

Everything users run is pure Mojo. Two rules apply to every milestone:

- **Portable from the start.** A kernel is done when it passes its checks on
  NVIDIA and compiles for AMD and Apple. Results on real AMD and Apple devices
  are recorded in the README as they come in.
- **Checked against an independent reference**, as the current kernels are.
  PyTorch and gsplat serve as development-only references for images and
  gradients. Users never install them.

## 1. Render standard splats at any size

- [x] Runtime image size, gaussian count and cameras
- [x] Prefix sum without the 1,048,576-element ceiling
- [x] EWA projection and shading, so standard 3DGS files render as trained
- [ ] Reuse scratch buffers between frames

Done when a multi-million-gaussian scene matches gsplat's image within a stated
tolerance. Met: 6.1M gaussians, maximum error 0.0042 (see the README).

## 2. Gradients

- [x] Backward pass for rasterization, projection and spherical harmonics
- [x] Finite-difference checks, and comparison with gsplat's gradients

Done when every parameter's gradient passes both checks. Met: see the README.

## 3. Train

- [x] COLMAP and image loading
- [x] L1 + SSIM loss, Adam, learning-rate schedule
- [x] Densification, pruning and opacity reset
- [x] PLY export, PSNR/SSIM evaluation, `train` and `render` commands

Done when a Mip-NeRF 360 scene trains to published 3DGS quality. The
whole loop is native Mojo. Met: the garden scene reaches 27.45 dB, and 27.41 dB
in the paper (see the README).

## 4. First release

- [ ] The same scene trained on at least two GPU vendors, results published
- [ ] Install instructions tested on a clean machine per platform

## Later

A thin, optional PyTorch wrapper for researchers once gradients work;
performance tuning, a viewer, anti-aliasing, MCMC densification, other camera
models.
