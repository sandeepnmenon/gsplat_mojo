"""Self-checking test for adding and removing gaussians during training.

  1. The gradient on the image predicts how the loss changes when the image
     shifts, and is averaged over the views that see each gaussian.
  2. One refinement of a made-up model gives exactly the gaussians, and the
     optimizer state, that a serial version on the host gives.
  3. Opacities are reset on schedule.
  4. A scene that starts with a tenth of its gaussians is trained well only if
     more can be added.
"""

from std.math import exp, log, sqrt
from max.gpu.host import DeviceBuffer, DeviceContext

from gsplat_kernels.config import DTYPE
from gsplat_kernels.model import Cameras, GaussianModel
from gsplat_kernels.optim import Adam, Parameter, upload
from gsplat_kernels.strategy import DefaultStrategy
from gsplat_kernels.utils_t import quat_to_rotmat, transpose
from gsplat_kernels.vec import Vec3, Vec4
from scene import rnd
from training_scene import (
    loss_and_gradient,
    make_optimizer,
    orbit_cameras,
    psnr,
    rough_start,
    true_model,
)

comptime EXTENT: Float32 = 10.0
comptime WIDTHS: List[Int] = [3, 4, 3, 1, 27]  # values per gaussian


def download(buf: DeviceBuffer[DTYPE]) raises -> List[Float32]:
    var values: List[Float32] = []
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            values.append(host[i])
    return values^


def check_state(ctx: DeviceContext) raises:
    var model = true_model(ctx)
    var cameras = orbit_cameras(ctx, [-0.2, 0.3])
    with cameras.ks.map_to_host() as ks:
        ks[9 + 2] += 90.0  # the second camera sees only some of the scene
    var target = rough_start(ctx).render(ctx, cameras).image.data.copy()
    var strategy = DefaultStrategy(ctx, model, EXTENT)
    var optimizer = make_optimizer(ctx, model)
    var done = loss_and_gradient(ctx, model, cameras, target)
    strategy.step_post_backward(ctx, model, optimizer, 0, done.output)
    strategy.step_post_backward(ctx, model, optimizer, 1, done.output)

    var n = model.count
    var slopes = download(done.output.grad_means2d.value())
    var grad2d = download(strategy.grad2d)
    var views = download(strategy.view_count)
    var seen_once = 0
    with done.output.bins.counts.map_to_host() as counts:
        for g in range(n):
            var expected = 0.0
            var expected_views = 0
            for c in range(2):
                if counts[c * n + g] > 0:
                    # In units of half the image, for a loss per camera.
                    var x = Float64(slopes[(c * n + g) * 2]) * 80.0 * 2.0
                    var y = Float64(slopes[(c * n + g) * 2 + 1]) * 60.0 * 2.0
                    expected += 2.0 * sqrt(x * x + y * y)
                    expected_views += 2
            seen_once += Int(expected_views == 2)
            if Int(views[g]) != expected_views:
                raise Error(t"gaussian {g} was seen {views[g]} times")
            if not abs(Float64(grad2d[g]) - expected) <= 1e-5 * expected:
                raise Error(t"gaussian {g}: gradient sum {grad2d[g]}")
    if seen_once < 20:
        raise Error("the second camera sees too much for this test")

    # Moving a camera's principal point moves every projected centre alike.
    for axis in range(2):
        var predicted = 0.0
        for g in range(n):
            predicted += Float64(slopes[g * 2 + axis])
        var change = 0.0
        for side in [Float32(1.0), -1.0]:
            with cameras.ks.map_to_host() as ks:
                ks[axis * 3 + 2] += side * 0.02
            var loss = loss_and_gradient(ctx, model, cameras, target).loss
            change += Float64(side * loss) / 0.04
            with cameras.ks.map_to_host() as ks:
                ks[axis * 3 + 2] -= side * 0.02
        print(t"  shifting axis {axis}: loss slope {change}, sum {predicted}")
        if not abs(change - predicted) <= 0.05 * abs(change):
            raise Error("the gradient on the image is wrong")


struct MadeUp(Movable):
    """A model with every kind of gaussian, and a state to refine it from."""

    var model: GaussianModel
    var optimizer: Adam
    var strategy: DefaultStrategy

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        var values: List[List[Float32]] = []
        for p in range(5):
            var width = materialize[WIDTHS]()[p]
            var list: List[Float32] = []
            for i in range(n * width):
                list.append(rnd(i, 10 + p) - 0.5)
            values.append(list^)
        for g in range(n):
            # Largest scale: below 0.1 for some, above it for others, and
            # above 1, where only being split may save it, for a few.
            var size = exp(7.0 * rnd(g * 7, 1) - 6.0)
            for k in range(3):
                values[2][g * 3 + k] = log(size * (1.0 - 0.3 * Float32(k)))
            values[3][g] = -8.0 + 10.0 * rnd(g * 31, 2)
        self.model = GaussianModel(
            n,
            2,
            Parameter(ctx, values[0]),
            Parameter(ctx, values[1]),
            Parameter(ctx, values[2]),
            Parameter(ctx, values[3]),
            Parameter(ctx, values[4]),
        )
        self.optimizer = make_optimizer(ctx, self.model)
        for p in range(5):
            var size = n * materialize[WIDTHS]()[p]
            var m: List[Float32] = []
            var v: List[Float32] = []
            for i in range(size):
                m.append(1.0 + rnd(i, 20 + p))
                v.append(1.0 + rnd(i, 30 + p))
            self.optimizer.exp_avg[p] = upload(ctx, m)
            self.optimizer.exp_avg_sq[p] = upload(ctx, v)
        var strategy = DefaultStrategy(ctx, self.model, EXTENT)
        var grad2d: List[Float32] = []
        var views: List[Float32] = []
        for g in range(n):
            views.append(Float32(g % 5))
            grad2d.append(0.0008 * rnd(g, 3) * Float32(g % 5))
        strategy.grad2d = upload(ctx, grad2d)
        strategy.view_count = upload(ctx, views)
        self.strategy = strategy^


def check_refine(
    ctx: DeviceContext, n: Int, prune_large: Bool, max_count: Int = 1 << 31
) raises:
    var before = MadeUp(ctx, n)
    var after = MadeUp(ctx, n)
    after.strategy.max_count = max_count
    after.strategy.refine(
        ctx, after.model, after.optimizer, prune_large=prune_large, seed=7
    )

    var old: List[List[Float32]] = []
    var new: List[List[Float32]] = []
    var old_params = before.model.parameters()
    var new_params = after.model.parameters()
    for p in range(5):
        old.append(download(old_params[p].data))
        old.append(download(before.optimizer.exp_avg[p]))
        old.append(download(before.optimizer.exp_avg_sq[p]))
        # Through the optimizer, which must hold the model's new tensors.
        new.append(download(after.optimizer.param_groups[p].param.data))
        new.append(download(after.optimizer.exp_avg[p]))
        new.append(download(after.optimizer.exp_avg_sq[p]))
        if download(new_params[p].data) != new[p * 3]:
            raise Error("the model and the optimizer have different tensors")
        for slope in download(new_params[p].grad):
            if slope != 0.0:
                raise Error("a gradient does not start at zero")
        if len(new[p * 3]) != after.model.count * materialize[WIDTHS]()[p]:
            raise Error("a tensor does not fit the number of gaussians")

    # With a limit, only those with the largest gradients grow.
    var threshold: Float32 = 0.0002
    while True:
        var count = 0
        for g in range(n):
            var grows = g % 5 > 0 and 0.0008 * rnd(g, 3) > threshold
            var size = exp(old[2 * 3][g * 3])
            if grows and size > 0.1:
                size /= 1.6
            var opacity = 1.0 / (1.0 + exp(-old[3 * 3][g]))
            if opacity >= 0.005 and not (prune_large and size > 1.0):
                count += 2 if grows else 1
        if count <= max(max_count, n):
            break
        threshold *= 2.0
    if max_count < 1 << 31 and threshold == 0.0002:
        raise Error("the made-up model stays below the limit")

    var j = 0  # new gaussian
    var n_split = 0
    var n_twins = 0
    var n_removed = 0
    var n_saved = 0  # too large, but not once they are split
    var sums = Vec3()
    var squares = Vec3()
    for g in range(n):
        var size = exp(old[2 * 3][g * 3])
        var opacity = 1.0 / (1.0 + exp(-old[3 * 3][g]))
        var grows = g % 5 > 0 and 0.0008 * rnd(g, 3) > threshold
        var splits = grows and size > 0.1
        n_saved += Int(splits and 1.0 < size < 1.6)
        if splits:
            size /= 1.6
        if opacity < 0.005 or (prune_large and size > 1.0):
            n_removed += 1
            continue
        n_split += Int(splits)
        n_twins += Int(grows and not splits)
        for copy in range(2 if grows else 1):
            var is_new = splits or copy == 1
            for t in range(15):
                var width = materialize[WIDTHS]()[t // 3]
                var is_state = t % 3 > 0
                for k in range(width):
                    var expected = old[t][g * width + k]
                    if is_state and is_new:
                        expected = 0.0
                    elif t == 2 * 3 and splits:
                        expected -= log(Float32(1.6))
                    elif t == 0 and splits:
                        continue  # moved at random, see below
                    var got = new[t][j * width + k]
                    if not abs(got - expected) <= 1e-6:
                        raise Error(
                            t"gaussian {g}, tensor {t}: {got}, not {expected}"
                        )
            if splits:
                # Undo the original's rotation and size: a standard normal.
                var q = Vec4(
                    old[3][g * 4],
                    old[3][g * 4 + 1],
                    old[3][g * 4 + 2],
                    old[3][g * 4 + 3],
                )
                var moved = Vec3(
                    new[0][j * 3] - old[0][g * 3],
                    new[0][j * 3 + 1] - old[0][g * 3 + 1],
                    new[0][j * 3 + 2] - old[0][g * 3 + 2],
                )
                var local = transpose(quat_to_rotmat(q.unit_vector())) * moved
                for k in range(3):
                    var z = local[k] / exp(old[2 * 3][g * 3 + k])
                    sums[k] = sums[k] + z
                    squares[k] = squares[k] + z * z
            j += 1
    if j != after.model.count:
        raise Error(t"{after.model.count} gaussians, expected {j}")
    print(
        t"  {n} -> {j}: {n_twins} duplicated, {n_split} split,"
        t" {n_removed} removed"
    )
    if n > 1000 and max_count == 1 << 31:
        if min(n_twins, min(n_split, n_removed)) < n // 20 or n_saved < 50:
            raise Error("the made-up model leaves a case out")
        var m = Float32(2 * n_split)
        for k in range(3):
            # Five standard errors.
            if not (
                abs(sums[k] / m) < 5.0 / sqrt(m)
                and abs(squares[k] / m - 1.0) < 5.0 * sqrt(2.0 / m)
            ):
                raise Error("split gaussians are not placed as they should be")

    # Everything still fits together.
    after.optimizer.step(ctx)
    ctx.synchronize()


def check_schedule(ctx: DeviceContext) raises:
    var model = true_model(ctx)
    var n = model.count
    var cameras = orbit_cameras(ctx, [0.0])
    var target = rough_start(ctx).render(ctx, cameras).image.data.copy()
    var strategy = DefaultStrategy(ctx, model, EXTENT)
    var optimizer = make_optimizer(ctx, model)

    def run(step: Int) raises {mut model, mut optimizer, mut strategy, imm}:
        var done = loss_and_gradient(ctx, model, cameras, target)
        optimizer.step(ctx)
        strategy.step_post_backward(ctx, model, optimizer, step, done.output)

    for step in [100, 500, 601, 15_000]:
        run(step)
        if model.count != n:
            raise Error(t"step {step} must not refine")
    run(600)
    if model.count == n:
        raise Error("step 600 must refine")

    var before = download(model.logit_opacities.data)
    strategy.refine_start = 4000  # leaves only the reset
    run(3000)
    var after = download(model.logit_opacities.data)
    for i in range(len(before)):
        if not 1.0 / (1.0 + exp(-after[i])) <= 0.010001:
            raise Error("an opacity was not reset")
    for value in download(optimizer.exp_avg[3]):
        if value != 0.0:
            raise Error("the opacities' optimizer state was not reset")
    print("  refines and resets when it should")


def check_training(ctx: DeviceContext) raises:
    var truth = true_model(ctx)
    var cameras: List[Cameras] = []
    var targets: List[DeviceBuffer[DTYPE]] = []
    for yaw in [Float32(-0.45), -0.27, -0.09, 0.09, 0.27, 0.45]:
        cameras.append(orbit_cameras(ctx, [yaw]))
        targets.append(
            truth.render(ctx, cameras[len(cameras) - 1]).image.data.copy()
        )
    var unseen = orbit_cameras(ctx, [0.18])
    var unseen_target = truth.render(ctx, unseen).image.data.copy()

    var results: List[Float64] = []
    for grows in [False, True]:
        var model = rough_start(ctx, count=40)
        var optimizer = make_optimizer(ctx, model)
        var strategy = DefaultStrategy(ctx, model, EXTENT)
        for step in range(1500):
            optimizer.zero_grad()
            var view = step % len(cameras)
            var done = loss_and_gradient(
                ctx, model, cameras[view], targets[view]
            )
            optimizer.step(ctx)
            if grows and step < 1000:
                strategy.step_post_backward(
                    ctx, model, optimizer, step, done.output
                )
        results.append(psnr(ctx, model, unseen, unseen_target))
        print(
            t"  from 40 to {model.count} gaussians: unseen view at"
            t" {results[len(results) - 1]} dB"
        )
    if not results[1] > results[0] + 5.0:
        raise Error("adding gaussians did not help")


def main() raises:
    var ctx = DeviceContext()
    print("Gradient on the image:")
    check_state(ctx)
    print("Refinement:")
    check_refine(ctx, 5000, prune_large=False)
    check_refine(ctx, 5000, prune_large=True)
    check_refine(ctx, 3, prune_large=False)
    check_refine(ctx, 5000, prune_large=False, max_count=5500)
    check_refine(ctx, 5000, prune_large=False, max_count=10)
    print("Schedule:")
    check_schedule(ctx)
    print("Training from too few gaussians:")
    check_training(ctx)
    print("PASS: gaussians are added and removed as they should be")
