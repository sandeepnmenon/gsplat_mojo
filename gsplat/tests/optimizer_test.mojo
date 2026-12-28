"""Self-checking test for the optimizer and the whole training step.

Adam is compared with values from PyTorch. The gradient of the loss by every
kind of parameter must predict how the loss really changes. Then a scene is
rendered from a few cameras, and a rough start is trained on those images until
it also matches a view it never saw.
"""

from std.math import cos, sin
from std.time import perf_counter
from max.gpu.host import DeviceBuffer, DeviceContext

from gsplat_kernels.config import DTYPE
from gsplat_kernels.model import Cameras
from gsplat_kernels.optim import Adam, Parameter, ParamGroup, exponential_lr
from training_scene import (
    loss_and_gradient,
    make_optimizer,
    orbit_cameras,
    psnr,
    rough_start,
    true_model,
)

comptime STEPS = 1000
comptime LOSS_CHANGE = 3e-4  # predicted, in the gradient check


def check_adam(ctx: DeviceContext) raises:
    """Six steps with changing gradients and one decaying learning rate."""
    var p = Parameter(ctx, [Float32(1.0), -2.0, 0.5, 3.0])
    var q = Parameter(ctx, [Float32(0.25), 4.0])
    # The same as `p`, except that every second value learns 5 times slower.
    var r = Parameter(ctx, [Float32(1.0), -2.0, 0.5, 3.0])
    var optimizer = Adam(
        ctx,
        [
            ParamGroup(p, 0.1),
            ParamGroup(q, 0.01),
            ParamGroup(r, 0.1, row_size=2, n_first=1, lr_rest=0.02),
        ],
        eps=1e-15,
    )
    for step in range(6):
        optimizer.zero_grad()
        for param in [p.copy(), r.copy()]:
            with param.grad.map_to_host() as host:
                for i in range(4):
                    host[i] += Float32(
                        sin(Float64(step + i)) * 10.0 ** Float64(i - 2)
                    )
        with q.grad.map_to_host() as host:
            for i in range(2):
                host[i] += Float32(cos(Float64(step + i)))
        optimizer.param_groups[1].lr = 0.01 * 0.5 ** Float64(step)
        optimizer.step(ctx)

    # From `torch.optim.Adam` with the same settings.
    var expected: List[Float32] = [
        0.745441079,
        -2.28672194,
        0.39563328,
        3.14093876,
        0.234424978,
        3.99189615,
        0.745441079,
        -2.0 + (-2.28672194 + 2.0) / 5.0,
        0.39563328,
        3.0 + (3.14093876 - 3.0) / 5.0,
    ]
    var got: List[Float32] = []
    with p.data.map_to_host() as host:
        for i in range(4):
            got.append(host[i])
    with q.data.map_to_host() as host:
        for i in range(2):
            got.append(host[i])
    with r.data.map_to_host() as host:
        for i in range(4):
            got.append(host[i])
    for i in range(10):
        if not abs(got[i] - expected[i]) <= 1e-6:
            raise Error(t"Adam: {got[i]} where PyTorch has {expected[i]}")
    print("Adam: matches PyTorch over 6 steps")


def check_schedule() raises:
    # Halfway through, the rate is the geometric mean of the two ends.
    for step, expected in [(0, 1e-2), (50, 1e-3), (100, 1e-4), (200, 1e-4)]:
        var got = exponential_lr(step, 1e-2, 1e-4, max_steps=100)
        if not abs(got / expected - 1.0) < 1e-12:
            raise Error(t"exponential_lr: {got} at step {step}")


def move_along(param: Parameter, slopes: List[Float32], step: Float64) raises:
    with param.data.map_to_host() as host:
        for i in range(len(slopes)):
            host[i] += Float32(step * Float64(slopes[i]))


def check_gradients(ctx: DeviceContext) raises:
    """Move each parameter along its gradient. The loss must change by the
    gradient's squared length times the step.

    Up to a few percent: a gaussian ends abruptly where it falls to MIN_ALPHA,
    and gradients leave out that this edge moves too. With a MIN_ALPHA of 1e-5
    all five agree to 0.1%.
    """
    var model = true_model(ctx)
    var cameras = orbit_cameras(ctx, [-0.2, 0.3])
    var target = rough_start(ctx).render(ctx, cameras).image.data.copy()
    _ = loss_and_gradient(ctx, model, cameras, target)

    var names = ["means", "quats", "log_scales", "logit_opacities", "sh"]
    var params = model.parameters()
    var all_slopes: List[List[Float32]] = []
    for param in params:
        var slopes: List[Float32] = []
        with param.grad.map_to_host() as host:
            for i in range(len(param.grad)):
                slopes.append(host[i])
        all_slopes.append(slopes^)

    for p in range(len(params)):
        var squared: Float64 = 0.0
        for slope in all_slopes[p]:
            squared += Float64(slope) ** 2
        var step = LOSS_CHANGE / squared
        move_along(params[p], all_slopes[p], step)
        var above = loss_and_gradient(ctx, model, cameras, target).loss
        move_along(params[p], all_slopes[p], -2.0 * step)
        var below = loss_and_gradient(ctx, model, cameras, target).loss
        move_along(params[p], all_slopes[p], step)
        var ratio = Float64(above - below) / (2.0 * LOSS_CHANGE)
        print(t"  {names[p]}: the loss changes {ratio} times as predicted")
        if not abs(ratio - 1.0) < 0.05:
            raise Error(t"the gradient by {names[p]} is wrong")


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

    var model = rough_start(ctx)
    var optimizer = make_optimizer(ctx, model)
    var psnr_before = psnr(ctx, model, unseen, unseen_target)
    var first_loss: Float32 = 0.0
    var last_loss: Float32 = 0.0
    var start = perf_counter()
    for step in range(STEPS):
        optimizer.param_groups[0].lr = exponential_lr(
            step, 1.6e-3, 1.6e-5, max_steps=STEPS
        )
        var view = step % len(cameras)
        optimizer.zero_grad()
        var loss = loss_and_gradient(
            ctx, model, cameras[view], targets[view]
        ).loss
        optimizer.step(ctx)
        if step < len(cameras):
            first_loss += loss / Float32(len(cameras))
        if step >= STEPS - len(cameras):
            last_loss += loss / Float32(len(cameras))
        if step % 100 == 0:
            print(t"  step {step}: loss {loss}")
    var seconds = perf_counter() - start
    var psnr_after = psnr(ctx, model, unseen, unseen_target)
    print(t"  {STEPS} steps in {seconds} s")
    print(t"  loss {first_loss} -> {last_loss}")
    print(t"  unseen view, PSNR {psnr_before} -> {psnr_after} dB")
    if not (last_loss < 0.05 * first_loss and psnr_before < 25.0):
        raise Error("training did not reduce the loss as expected")
    if not psnr_after > 40.0:
        raise Error("the trained scene does not match the unseen view")


def main() raises:
    var ctx = DeviceContext()
    check_adam(ctx)
    check_schedule()
    print("Gradients of the loss:")
    check_gradients(ctx)
    print("Training:")
    check_training(ctx)
    print("PASS: optimizer, gradients and training")
