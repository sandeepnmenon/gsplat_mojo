"""Trains a splat on posed photos: `pixi run train <scene>`."""

from std.os import makedirs
from std.os.path import dirname
from std.sys import exit, stderr
from std.time import perf_counter
from max.gpu.host import DeviceContext

from gsplat_kernels.colmap import load_colmap
from gsplat_kernels.ply import save_ply
from gsplat_kernels.trainer import Trainer, evaluate, gaussians_that_fit
from options import Options

comptime USAGE = """Train a gaussian splat on photos.

usage: pixi run train <scene> [options]

  <scene>             folder with the photos and COLMAP's sparse/0
  --output FILE       where to save the splat (splat.ply)
  --images FOLDER     folder of photos in the scene (images)
  --downscale N       shrink the photos N times (until they fit 1600 pixels)
  --steps N           photos to train on, one after another (30000)
  --test-every N      keep every Nth photo out of training, to measure the
                      quality on; 0 trains on all of them (8)
  --max-gaussians N   lower this if the GPU runs out of memory (by GPU memory)
"""
comptime PRINT_EVERY = 500
comptime FIRST_RESULT = 7000  # steps; save and measure here too


def run() raises:
    var options = Options(
        USAGE,
        [
            "output",
            "images",
            "downscale",
            "steps",
            "test-every",
            "max-gaussians",
        ],
    )
    var output = options.text("output", "splat.ply")
    var steps = options.count("steps", 30_000)
    var test_every = options.count("test-every", 8)
    var scene = load_colmap(
        options.input,
        images=options.text("images", "images"),
        downscale=options.count("downscale", 0),
    )
    var training: List[Int] = []
    var held_out: List[Int] = []
    for i in range(len(scene.views)):
        if test_every > 0 and i % test_every == 0:
            held_out.append(i)
        else:
            training.append(i)
    print(
        t"{len(training)} photos to train on, {len(held_out)} held out, the"
        t" first {scene.views[0].width}x{scene.views[0].height};"
        t" {scene.points.count} points"
    )

    # Find out now rather than after training if this cannot be written.
    if dirname(output) != "":
        makedirs(dirname(output), exist_ok=True)
    with open(output, "a"):
        pass

    var ctx = DeviceContext()
    var limit = options.count("max-gaussians", 0)
    if limit == 0:
        limit = gaussians_that_fit(ctx, scene)
    print(t"at most {limit} gaussians", flush=True)
    var trainer = Trainer(ctx, scene, training^)
    trainer.strategy.max_count = limit

    var start = perf_counter()
    var total_loss: Float32 = 0.0
    while trainer.step < steps:
        total_loss += trainer.train_step(ctx, scene)
        var step = trainer.step
        if step % PRINT_EVERY == 0:
            var seconds = Int(perf_counter() - start)
            print(
                (
                    t"step {step}: loss {total_loss / PRINT_EVERY},"
                    t" {trainer.model.count} gaussians, {seconds} s"
                ),
                flush=True,
            )
            total_loss = 0.0
        if step == FIRST_RESULT or step == steps:
            save_ply(output, trainer.model)
            print(t"saved {output}")
            if len(held_out) > 0:
                var quality = evaluate(ctx, trainer.model, scene, held_out)
                print(
                    (
                        t"held-out photos: PSNR {quality.psnr} dB,"
                        t" SSIM {quality.ssim}"
                    ),
                    flush=True,
                )


def main():
    try:
        run()
    except error:
        if "out of memory" in String(error):
            print(
                (
                    "error: the GPU ran out of memory; try a lower"
                    " --max-gaussians, or a higher --downscale"
                ),
                file=stderr,
            )
        else:
            print("error:", error, file=stderr)
        exit(1)
