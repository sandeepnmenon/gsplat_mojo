"""A synthetic scene to train on, shared by the training tests."""

from std.math import cos, log, log10, sin
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import TileTensor

from gsplat_kernels.config import DTYPE
from gsplat_kernels.losses import image_loss
from gsplat_kernels.model import Cameras, GaussianModel, RenderOutput
from gsplat_kernels.optim import Adam, Parameter, ParamGroup
from gsplat_kernels.spherical_harmonics import SH_C0
from device_scene import upload
from scene import intrinsics, rnd, spread_scene

comptime N = 400
comptime WIDTH = 160
comptime HEIGHT = 120
comptime SH_DEGREE = 1
comptime N_COEFFS = (SH_DEGREE + 1) * (SH_DEGREE + 1)
comptime ORBIT_DEPTH: Float32 = 3.5  # the cameras turn around this point


def orbit_cameras(ctx: DeviceContext, yaws: List[Float32]) raises -> Cameras:
    var viewmats: List[Float32] = []
    var ks: List[Float32] = []
    for yaw in yaws:
        var c = cos(yaw)
        var s = sin(yaw)
        # x_cam = R (x - p) + p, for p on the optical axis.
        viewmats.extend([c, 0.0, s, -s * ORBIT_DEPTH])
        viewmats.extend([Float32(0.0), 1.0, 0.0, 0.0])
        viewmats.extend([-s, 0.0, c, (1.0 - c) * ORBIT_DEPTH])
        viewmats.extend([Float32(0.0), 0.0, 0.0, 1.0])
        ks.extend(intrinsics(140.0, WIDTH / 2, HEIGHT / 2))
    return Cameras(
        len(yaws), WIDTH, HEIGHT, upload(ctx, viewmats), upload(ctx, ks)
    )


def true_model(ctx: DeviceContext) raises -> GaussianModel:
    var scene = spread_scene(N)
    var log_scales: List[Float32] = []
    var logits: List[Float32] = []
    var sh: List[Float32] = []
    for g in range(N):
        for a in range(3):
            log_scales.append(log(scene.scales[g * 3 + a]))
        var o = scene.opacities[g]
        logits.append(log(o / (1.0 - o)))
        for i in range(N_COEFFS):
            for k in range(3):
                if i == 0:
                    sh.append((scene.colors[g * 3 + k] - 0.5) / SH_C0)
                else:
                    sh.append(0.4 * (rnd(g, 100 + 3 * i + k) - 0.5))
    return GaussianModel(
        N,
        SH_DEGREE,
        Parameter(ctx, scene.means),
        Parameter(ctx, scene.quats),
        Parameter(ctx, log_scales),
        Parameter(ctx, logits),
        Parameter(ctx, sh),
    )


def rough_start(ctx: DeviceContext, count: Int = N) raises -> GaussianModel:
    """Displaced grey balls: what a sparse point cloud would give. With a
    smaller `count`, the rest of the scene has none."""
    var scene = spread_scene(N)
    var means: List[Float32] = []
    var quats: List[Float32] = []
    for g in range(count):
        for a in range(3):
            means.append(scene.means[g * 3 + a] + 0.1 * (rnd(g, 200 + a) - 0.5))
        quats.extend([Float32(0.0), 0.0, 0.0, 1.0])
    return GaussianModel(
        count,
        SH_DEGREE,
        Parameter(ctx, means),
        Parameter(ctx, quats),
        Parameter(
            ctx, List[Float32](length=count * 3, fill=log(Float32(0.08)))
        ),
        Parameter(ctx, List[Float32](length=count, fill=0.0)),
        Parameter(ctx, List[Float32](length=count * N_COEFFS * 3, fill=0.0)),
    )


def psnr(
    ctx: DeviceContext,
    model: GaussianModel,
    cameras: Cameras,
    target: DeviceBuffer[DTYPE],
) raises -> Float64:
    var output = model.render(ctx, cameras)
    var total: Float64 = 0.0
    with output.image.data.map_to_host() as x, target.map_to_host() as y:
        for i in range(len(target)):
            total += Float64(x[i] - y[i]) ** 2
    return -10.0 * log10(total / Float64(len(target)))


@fieldwise_init
struct Pass(Movable):
    var loss: Float32
    var output: RenderOutput


def loss_and_gradient(
    ctx: DeviceContext,
    mut model: GaussianModel,
    cameras: Cameras,
    target: DeviceBuffer[DTYPE],
) raises -> Pass:
    var shape = cameras.image_shape()
    var output = model.render(ctx, cameras)
    var loss = image_loss(
        ctx,
        TileTensor(output.image.data, shape),
        TileTensor(target, shape),
        TileTensor(output.image.grad, shape),
    )
    model.backward(ctx, output)
    return Pass(loss, output^)


def make_optimizer(ctx: DeviceContext, model: GaussianModel) raises -> Adam:
    """The reference trainer's learning rates, for a scene 10 units across."""
    return Adam(
        ctx,
        [
            ParamGroup(model.means.copy(), lr=1.6e-3),
            ParamGroup(model.quats.copy(), lr=1e-3),
            ParamGroup(model.log_scales.copy(), lr=5e-3),
            ParamGroup(model.logit_opacities.copy(), lr=2.5e-2),
            ParamGroup(model.sh.copy(), lr=2.5e-3),
        ],
        eps=1e-15,
    )
