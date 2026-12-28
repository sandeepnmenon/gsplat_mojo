"""Self-checking test for training a scene from files to a saved splat.

Renders photos of a known scene, writes them as a COLMAP reconstruction, and
does what `pixi run train` and `pixi run render` do: load it, train on some of
the photos, measure on the others, save, load and measure again.
"""

from std.math import cos, log10, sin
from std.os import makedirs
from std.tempfile import TemporaryDirectory
from max.gpu.host import DeviceContext

from gsplat_kernels.colmap import load_colmap
from gsplat_kernels.image import save_png
from gsplat_kernels.ply import load_ply, save_ply
from gsplat_kernels.trainer import Trainer, evaluate
from training_scene import (
    HEIGHT,
    N,
    ORBIT_DEPTH,
    WIDTH,
    orbit_cameras,
    rough_start,
    true_model,
)
from writer import Writer

comptime STEPS = 2500
comptime N_VIEWS = 16


def write_scene(ctx: DeviceContext, folder: String) raises:
    makedirs(folder + "/sparse/0")
    makedirs(folder + "/images")
    var cameras = Writer()
    cameras.add(UInt64(1))
    cameras.add(Int32(1))  # id
    cameras.add(Int32(0))  # SIMPLE_PINHOLE
    cameras.add(UInt64(WIDTH))
    cameras.add(UInt64(HEIGHT))
    cameras.add_all([140.0, WIDTH / 2, HEIGHT / 2])
    cameras.save(folder + "/sparse/0/cameras.bin")

    var truth = true_model(ctx)
    var images = Writer()
    images.add(UInt64(N_VIEWS))
    for i in range(N_VIEWS):
        var yaw = Float32(i) / Float32(N_VIEWS - 1) - 0.5
        var name = String(chr(ord("a") + i), ".png")
        var output = truth.render(ctx, orbit_cameras(ctx, [yaw]))
        save_png(String(folder, "/images/", name), output.to_rgb())
        # The same pose as a rotation (w, x, y, z) and a translation.
        var half = Float64(yaw) / 2.0
        var depth = Float64(ORBIT_DEPTH)
        images.add(Int32(i))
        images.add_all([cos(half), 0.0, sin(half), 0.0])
        images.add_all(
            [
                -sin(2.0 * half) * depth,
                0.0,
                (1.0 - cos(2.0 * half)) * depth,
            ]
        )
        images.add(Int32(1))
        images.add_text(name)
        images.add(UInt64(0))
    images.save(folder + "/sparse/0/images.bin")

    var points = Writer()
    points.add(UInt64(N))
    with rough_start(ctx).means.data.map_to_host() as means:
        for i in range(N):
            points.add(UInt64(i))
            for k in range(3):
                points.add(Float64(means[i * 3 + k]))
            for _ in range(3):
                points.add(UInt8(128))
            points.add(Float64(0.0))
            points.add(UInt64(0))
    points.save(folder + "/sparse/0/points3D.bin")


def check_rates(trainer: Trainer, position_rate: Float64) raises:
    """The original paper's learning rates."""
    ref groups = trainer.optimizer.param_groups
    var expected = [position_rate, 1e-3, 5e-3, 2.5e-2, 2.5e-3]
    for i in range(5):
        if not abs(groups[i].lr / expected[i] - 1.0) < 1e-6:
            raise Error(t"parameter {i} learns at {groups[i].lr}")
    if (
        groups[4].row_size != 16 * 3
        or groups[4].n_first != 3
        or groups[4].lr_rest != 1.25e-4
    ):
        raise Error("the view-dependent colour learns at the wrong rate")


def check(ctx: DeviceContext, folder: String) raises:
    write_scene(ctx, folder)
    var scene = load_colmap(folder)
    var training: List[Int] = []
    var held_out: List[Int] = []
    for i in range(N_VIEWS):
        (held_out if i % 8 == 3 else training).append(i)

    var trainer = Trainer(ctx, scene, training.copy())
    var before = evaluate(ctx, trainer.model, scene, held_out)
    var times_used = List[Int](length=N_VIEWS, fill=0)
    var orders: List[List[Int]] = []
    while trainer.step < STEPS:
        if trainer.step % len(training) == 0 and len(trainer.queue) > 0:
            raise Error("a photo was left out")
        _ = trainer.train_step(ctx, scene)
        if len(trainer.queue) == len(training) - 1:
            orders.append(trainer.queue.copy())
        for i in trainer.queue:
            times_used[i] += 1
        var degree = min((trainer.step - 1) // 1000, 3)
        if trainer.model.sh_degree != degree:
            raise Error(t"colour of degree {trainer.model.sh_degree}")
        if trainer.step == 1:
            check_rates(trainer, 1.6e-4 * Float64(scene.extent()))
    # 2499 of 30,000 steps from 1.6e-4 to 1.6e-6, which is 100 times less.
    var decay = 0.01 ** (Float64(STEPS - 1) / 30_000.0)
    check_rates(trainer, 1.6e-4 * Float64(scene.extent()) * decay)
    for i in held_out:
        if times_used[i] > 0:
            raise Error("a photo to measure on was trained on")
    if orders[0] == orders[1]:
        raise Error("the photos always come in the same order")
    var after = evaluate(ctx, trainer.model, scene, held_out)
    print(t"  held-out photos: {before.psnr} -> {after.psnr} dB,", end="")
    print(t" SSIM {before.ssim} -> {after.ssim}")
    if not (before.psnr < 25.0 and after.psnr > 35.0 and after.ssim > 0.97):
        raise Error("the scene did not train well")

    save_ply(folder + "/splat.ply", trainer.model)
    var loaded = load_ply(ctx, folder + "/splat.ply")
    var again = evaluate(ctx, loaded, scene, held_out)
    if again.psnr != after.psnr or again.ssim != after.ssim:
        raise Error("the saved splat renders differently")
    print("  the saved splat renders the same")

    # The measurement agrees with one on the host, also for a splat so bright
    # that the images have to be limited to 1.
    with loaded.sh.data.map_to_host() as sh:
        for g in range(loaded.count):
            sh[g * 16 * 3] += 1.0
    var bright = evaluate(ctx, loaded, scene, held_out)
    var mean = 0.0
    for i in held_out:
        ref view = scene.views[i]
        var output = loaded.render(ctx, view.cameras(ctx))
        var squares = 0.0
        with output.image.data.map_to_host() as image:
            for j in range(len(view.pixels)):
                var x = Float64(image[j]).clamp(0.0, 1.0)
                squares += (x - Float64(view.pixels[j]) / 255.0) ** 2
        mean -= 10.0 * log10(squares / Float64(len(view.pixels)))
    mean /= Float64(len(held_out))
    if not abs(mean - bright.psnr) < 1e-3:
        raise Error(t"PSNR {bright.psnr}, but {mean} on the host")


def main() raises:
    var ctx = DeviceContext()
    with TemporaryDirectory() as folder:
        check(ctx, folder)
    print("PASS: a scene trains from files to a saved splat")
