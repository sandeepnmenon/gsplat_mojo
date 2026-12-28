"""Trains gaussians on a scene's photos, and measures how well they match.

    var trainer = Trainer(ctx, scene, training_views)
    while trainer.step < 30_000:
        _ = trainer.train_step(ctx, scene)
    print(evaluate(ctx, trainer.model, scene, held_out_views).psnr)
    save_ply("scene.ply", trainer.model)

The schedule and learning rates are those of the original 3DGS paper.
"""

from std.random import seed, shuffle
from max.gpu.host import DeviceContext
from layout import TileTensor

from gsplat_kernels.colmap import Scene
from gsplat_kernels.losses import clamp_image, image_loss, psnr, ssim
from gsplat_kernels.model import GaussianModel
from gsplat_kernels.optim import Adam, ParamGroup, exponential_lr
from gsplat_kernels.strategy import DefaultStrategy

comptime SH_DEGREE_EVERY = 1000  # steps


struct Trainer(Movable):
    var model: GaussianModel
    var optimizer: Adam
    var strategy: DefaultStrategy
    var step: Int  # steps done so far
    var max_sh_degree: Int
    var extent: Float64
    var views: List[Int]  # those of the scene to train on
    var queue: List[Int]  # those still to come before all have been used

    def __init__(
        out self,
        ctx: DeviceContext,
        scene: Scene,
        var views: List[Int],
        max_sh_degree: Int = 3,
    ) raises:
        if len(views) == 0:
            raise Error("Trainer: there are no photos to train on")
        self.model = GaussianModel.from_points(
            ctx, scene.points.positions, scene.points.colors, max_sh_degree
        )
        ref model = self.model
        self.optimizer = Adam(
            ctx,
            [
                ParamGroup(model.means, lr=0.0),  # see train_step
                ParamGroup(model.quats, lr=1e-3),
                ParamGroup(model.log_scales, lr=5e-3),
                ParamGroup(model.logit_opacities, lr=2.5e-2),
                # The plain colour learns faster than what depends on the view.
                ParamGroup(
                    model.sh,
                    lr=2.5e-3,
                    row_size=3 * (max_sh_degree + 1) ** 2,
                    n_first=3,
                    lr_rest=2.5e-3 / 20.0,
                ),
            ],
            eps=1e-15,
        )
        self.strategy = DefaultStrategy(ctx, model, scene.extent())
        self.step = 0
        self.max_sh_degree = max_sh_degree
        self.extent = Float64(scene.extent())
        self.views = views^
        self.queue = []
        seed(0)

    def train_step(
        mut self, ctx: DeviceContext, scene: Scene
    ) raises -> Float32:
        """Train on one photo, and return the loss."""
        if len(self.queue) == 0:
            self.queue = self.views.copy()
            shuffle(self.queue)
        ref view = scene.views[self.queue.pop()]
        self.model.sh_degree = min(
            self.step // SH_DEGREE_EVERY, self.max_sh_degree
        )
        self.optimizer.param_groups[0].lr = self.extent * exponential_lr(
            self.step, 1.6e-4, 1.6e-6, max_steps=30_000
        )

        var cameras = view.cameras(ctx)
        var target = view.target(ctx)
        var shape = cameras.image_shape()
        self.optimizer.zero_grad()
        var output = self.model.render(ctx, cameras)
        var loss = image_loss(
            ctx,
            TileTensor(output.image.data, shape),
            TileTensor(target, shape),
            TileTensor(output.image.grad, shape),
        )
        self.model.backward(ctx, output)
        self.optimizer.step(ctx)
        self.strategy.step_post_backward(
            ctx, self.model, self.optimizer, self.step, output
        )
        self.step += 1
        return loss


@fieldwise_init
struct Quality(Copyable, Movable):
    """How well renders match photos, averaged over the photos."""

    var psnr: Float64  # in dB; higher is better
    var ssim: Float64  # 1 for identical images


def evaluate(
    ctx: DeviceContext, model: GaussianModel, scene: Scene, views: List[Int]
) raises -> Quality:
    var total = Quality(0.0, 0.0)
    for i in views:
        var cameras = scene.views[i].cameras(ctx)
        var shape = cameras.image_shape()
        var target = scene.views[i].target(ctx)
        var output = model.render(ctx, cameras)
        var image = TileTensor(output.image.data, shape)
        clamp_image(ctx, image)
        total.psnr += psnr(ctx, image.as_imm(), TileTensor(target, shape))
        total.ssim += Float64(
            ssim(
                ctx,
                image.as_imm(),
                TileTensor(target, shape),
                TileTensor(output.image.grad, shape),  # not needed
            )
        )
    var n = Float64(len(views))
    return Quality(total.psnr / n, total.ssim / n)


def gaussians_that_fit(ctx: DeviceContext, scene: Scene) raises -> Int:
    """How many gaussians can be trained in the memory that is free now.

    Measured on the Mip-NeRF 360 garden scene, one takes up to 1420 bytes, for
    its values, their gradients, Adam's averages and the lists for each image.
    """
    var n_pixels = 0
    for view in scene.views:
        n_pixels = max(n_pixels, view.width * view.height)
    var for_images = n_pixels * 240  # about 20 images of three floats
    var free = Int(ctx.get_memory_info()[0])
    return max(free - for_images, 0) // 1600
