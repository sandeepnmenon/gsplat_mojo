"""Adds gaussians where detail is missing and removes useless ones.

After the original 3DGS paper, with the names of gsplat's `DefaultStrategy`:

    var strategy = DefaultStrategy(ctx, model, scene.extent())
    for step in range(n_steps):
        ...
        model.backward(ctx, output)
        optimizer.step(ctx)
        strategy.step_post_backward(ctx, model, optimizer, step, output)

A gaussian that the loss keeps pulling across the image covers something it
cannot represent alone. If it is small it gets a twin; if it is large it is
split into two smaller ones. Gaussians that have become nearly transparent, or
far too large, are removed.
"""

from std.math import ceildiv, exp, log, sqrt
from std.random.philox import NormalRandom
from std.utils.numerics import max_finite
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import (
    DTYPE,
    IDTYPE,
    TPB,
    LayoutCN,
    LayoutCN2,
    LayoutN,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.model import GaussianModel, RenderOutput
from gsplat_kernels.optim import Adam, Parameter, zeros_like
from gsplat_kernels.scan import PrefixSum
from gsplat_kernels.utils_t import quat_to_rotmat
from gsplat_kernels.vec import Vec3, Vec4

# What happens to a gaussian.
comptime REMOVE: Int32 = 0
comptime KEEP: Int32 = 1
comptime DUPLICATE: Int32 = 2
comptime SPLIT: Int32 = 3

comptime SPLIT_SHRINK: Float32 = 1.6  # halves are this much smaller


struct DefaultStrategy(Movable):
    var scene_extent: Float32
    var prune_opacity: Float32  # remove below this
    var grow_grad2d: Float32  # duplicate or split above this
    var grow_scale3d: Float32  # split above, duplicate below; times the extent
    var prune_scale3d: Float32  # remove above this, times the extent
    var refine_start: Int  # steps
    var refine_stop: Int
    var refine_every: Int
    var reset_every: Int
    var max_count: Int  # add only as many gaussians as this allows
    # Since the last refinement, for each gaussian: the sum of its gradients on
    # the image, and the number of views it was in.
    var grad2d: DeviceBuffer[DTYPE]
    var view_count: DeviceBuffer[DTYPE]

    def __init__(
        out self,
        ctx: DeviceContext,
        model: GaussianModel,
        scene_extent: Float32,
    ) raises:
        self.scene_extent = scene_extent
        self.prune_opacity = 0.005
        self.grow_grad2d = 0.0002
        self.grow_scale3d = 0.01
        self.prune_scale3d = 0.1
        self.refine_start = 500
        self.refine_stop = 15_000
        self.refine_every = 100
        self.reset_every = 3000
        self.max_count = 1 << 31  # no limit in practice
        self.grad2d = zeros_like(ctx, model.logit_opacities.data)
        self.view_count = zeros_like(ctx, model.logit_opacities.data)

    def step_post_backward(
        mut self,
        ctx: DeviceContext,
        mut model: GaussianModel,
        mut optimizer: Adam,
        step: Int,
        output: RenderOutput,
    ) raises:
        """Call after every optimizer step, with the `output` that
        `model.backward` was given. The model's tensors may be new afterwards.
        """
        if step >= self.refine_stop:
            return
        self._update_state(ctx, output)
        if step > self.refine_start and step % self.refine_every == 0:
            self.refine(
                ctx,
                model,
                optimizer,
                prune_large=step > self.reset_every,
                seed=step,
            )
        if step > 0 and step % self.reset_every == 0:
            self.reset_opacities(ctx, model, optimizer)

    def _update_state(self, ctx: DeviceContext, output: RenderOutput) raises:
        ref cameras = output.cameras
        var c = cameras.count
        var n = len(self.grad2d)
        if len(output.opacities) != c * n:
            raise Error("strategy: the output is from a different model")
        if not output.grad_means2d:
            raise Error("strategy: call model.backward first")
        ctx.enqueue_function[update_state_kernel](
            TileTensor(
                output.grad_means2d.value(), row_major(c, n, Idx[2])
            ).as_imm(),
            TileTensor(output.bins.counts, row_major(c, n)).as_imm(),
            TileTensor(self.grad2d, row_major(n)),
            TileTensor(self.view_count, row_major(n)),
            # Measured in half images, and undoing the mean over cameras.
            Float32(cameras.width * c) / 2.0,
            Float32(cameras.height * c) / 2.0,
            grid_dim=ceildiv(n, TPB),
            block_dim=TPB,
        )

    def refine(
        mut self,
        ctx: DeviceContext,
        mut model: GaussianModel,
        mut optimizer: Adam,
        prune_large: Bool,
        seed: Int,
    ) raises:
        """Duplicate, split and remove gaussians, all in one go."""
        var prune_scale = max_finite[DTYPE]()
        if prune_large:
            prune_scale = self.prune_scale3d * self.scene_extent

        # Decide, and count how many gaussians each one turns into. The offsets
        # are their places in the new, gapless tensors.
        var n = model.count
        var actions = ctx.enqueue_create_buffer[IDTYPE](n)
        var copies = ctx.enqueue_create_buffer[IDTYPE](n)
        var offsets = ctx.enqueue_create_buffer[IDTYPE](n)
        var scan = PrefixSum(ctx, n)
        var new_n: Int
        var grow_grad2d = self.grow_grad2d
        while True:
            ctx.enqueue_function[decide_kernel](
                TileTensor(self.grad2d, row_major(n)).as_imm(),
                TileTensor(self.view_count, row_major(n)).as_imm(),
                TileTensor(
                    model.log_scales.data, row_major(n, Idx[3])
                ).as_imm(),
                TileTensor(model.logit_opacities.data, row_major(n)).as_imm(),
                TileTensor(actions, row_major(n)),
                TileTensor(copies, row_major(n)),
                self.prune_opacity,
                grow_grad2d,
                self.grow_scale3d * self.scene_extent,
                prune_scale,
                grid_dim=ceildiv(n, TPB),
                block_dim=TPB,
            )
            scan.run(ctx, copies, offsets)
            new_n = scan.total(ctx)
            if new_n <= max(self.max_count, n):
                break
            grow_grad2d *= 2.0  # too many: only add where it matters most
        if new_n == 0:
            raise Error("strategy: every gaussian became transparent")
        var sources = ctx.enqueue_create_buffer[IDTYPE](new_n)
        var origins = ctx.enqueue_create_buffer[IDTYPE](new_n)
        ctx.enqueue_function[place_kernel](
            TileTensor(actions, row_major(n)).as_imm(),
            TileTensor(copies, row_major(n)).as_imm(),
            TileTensor(offsets, row_major(n)).as_imm(),
            TileTensor(sources, row_major(new_n)),
            TileTensor(origins, row_major(new_n)),
            grid_dim=ceildiv(n, TPB),
            block_dim=TPB,
        )

        _rebuild(ctx, model.means, optimizer, n, sources, origins)
        _rebuild(ctx, model.quats, optimizer, n, sources, origins)
        _rebuild(ctx, model.log_scales, optimizer, n, sources, origins)
        _rebuild(ctx, model.logit_opacities, optimizer, n, sources, origins)
        _rebuild(ctx, model.sh, optimizer, n, sources, origins)
        model.count = new_n

        ctx.enqueue_function[split_kernel](
            TileTensor(origins, row_major(new_n)).as_imm(),
            TileTensor(model.quats.data, row_major(new_n, Idx[4])).as_imm(),
            TileTensor(model.means.data, row_major(new_n, Idx[3])),
            TileTensor(model.log_scales.data, row_major(new_n, Idx[3])),
            Int32(seed),
            grid_dim=ceildiv(new_n, TPB),
            block_dim=TPB,
        )
        self.grad2d = zeros_like(ctx, model.logit_opacities.data)
        self.view_count = zeros_like(ctx, model.logit_opacities.data)

    def reset_opacities(
        self, ctx: DeviceContext, model: GaussianModel, mut optimizer: Adam
    ) raises:
        """Make everything nearly transparent. What the images need becomes
        opaque again, and the rest, such as haze near a camera, is removed."""
        var highest = 2.0 * self.prune_opacity
        ctx.enqueue_function[clamp_kernel](
            TileTensor(model.logit_opacities.data, row_major(model.count)),
            log(highest / (1.0 - highest)),
            grid_dim=ceildiv(model.count, TPB),
            block_dim=TPB,
        )
        var i = optimizer.index_of(model.logit_opacities)
        optimizer.exp_avg[i].enqueue_fill(0.0)
        optimizer.exp_avg_sq[i].enqueue_fill(0.0)


def _rebuild(
    ctx: DeviceContext,
    mut param: Parameter,
    mut optimizer: Adam,
    n: Int,
    sources: DeviceBuffer[IDTYPE],
    origins: DeviceBuffer[IDTYPE],
) raises:
    """Give every new gaussian the values of its source, in the model and in
    the optimizer, whose averages start at zero for gaussians that are new."""
    var i = optimizer.index_of(param)
    var width = len(param.data) // n
    var values = _gather(ctx, param.data, width, sources, origins, False)
    param = Parameter(values, zeros_like(ctx, values))
    optimizer.param_groups[i].param = param.copy()
    optimizer.exp_avg[i] = _gather(
        ctx, optimizer.exp_avg[i], width, sources, origins, True
    )
    optimizer.exp_avg_sq[i] = _gather(
        ctx, optimizer.exp_avg_sq[i], width, sources, origins, True
    )


def _gather(
    ctx: DeviceContext,
    old: DeviceBuffer[DTYPE],
    width: Int,
    sources: DeviceBuffer[IDTYPE],
    origins: DeviceBuffer[IDTYPE],
    clear_new: Bool,
) raises -> DeviceBuffer[DTYPE]:
    var n = len(old) // width
    var new_n = len(sources)
    var new = ctx.enqueue_create_buffer[DTYPE](new_n * width)
    ctx.enqueue_function[gather_kernel](
        TileTensor(old, row_major(n, width)).as_imm(),
        TileTensor(sources, row_major(new_n)).as_imm(),
        TileTensor(origins, row_major(new_n)).as_imm(),
        TileTensor(new, row_major(new_n, width)),
        Int32(clear_new),
        grid_dim=ceildiv(new_n * width, TPB),
        block_dim=TPB,
    )
    return new^


def update_state_kernel(
    grad_means2d: ImmTileTensor[DTYPE, LayoutCN2, ImmUnsafeUntrackedOrigin],
    tile_counts: ImmTileTensor[IDTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    grad2d: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    view_count: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    x_scale: Float32,
    y_scale: Float32,
):
    comptime assert grad_means2d.flat_rank == 3
    comptime assert tile_counts.flat_rank == 2
    comptime assert grad2d.flat_rank == 1
    comptime assert view_count.flat_rank == 1
    var g = global_idx.x
    if g >= Int(grad2d.dim[0]()):
        return
    for c in range(Int(tile_counts.dim[0]())):
        if tile_counts[c, g] > 0:  # in this view
            var x: Float32 = grad_means2d[c, g, 0] * x_scale
            var y: Float32 = grad_means2d[c, g, 1] * y_scale
            grad2d[g] += sqrt(x * x + y * y)
            view_count[g] += 1.0


def decide_kernel(
    grad2d: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    view_count: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    log_scales: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    logit_opacities: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    actions: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    copies: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    prune_opacity: Float32,
    grow_grad2d: Float32,
    grow_scale: Float32,
    prune_scale: Float32,
):
    comptime assert grad2d.flat_rank == 1
    comptime assert view_count.flat_rank == 1
    comptime assert log_scales.flat_rank == 2
    comptime assert logit_opacities.flat_rank == 1
    comptime assert actions.flat_rank == 1
    comptime assert copies.flat_rank == 1
    var g = global_idx.x
    if g >= Int(grad2d.dim[0]()):
        return
    var scale = exp(
        max(log_scales[g, 0], max(log_scales[g, 1], log_scales[g, 2]))
    )
    var action = KEEP
    if grad2d[g] / max(view_count[g], 1.0) > grow_grad2d:
        action = SPLIT if scale > grow_scale else DUPLICATE
    if action == SPLIT:
        scale /= SPLIT_SHRINK
    var opacity: Float32 = 1.0 / (1.0 + exp(-logit_opacities[g]))
    if opacity < prune_opacity or scale > prune_scale:
        action = REMOVE
    actions[g] = action
    copies[g] = min(action, 2)


def place_kernel(
    actions: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    copies: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    offsets: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    sources: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    origins: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    """For every new gaussian, the old one it comes from and how it was made."""
    comptime assert actions.flat_rank == 1
    comptime assert copies.flat_rank == 1
    comptime assert offsets.flat_rank == 1
    comptime assert sources.flat_rank == 1
    comptime assert origins.flat_rank == 1
    var g = global_idx.x
    if g >= Int(actions.dim[0]()):
        return
    for i in range(Int(copies[g])):
        var j = Int(offsets[g]) + i
        sources[j] = Int32(g)
        # A duplicated gaussian itself stays as it is; only its twin is new.
        var is_original = actions[g] == DUPLICATE and i == 0
        origins[j] = KEEP if is_original else actions[g]


def gather_kernel(
    old: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    sources: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    origins: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    new: MutTileTensor[DTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
    clear_new: Int32,
):
    comptime assert old.flat_rank == 2
    comptime assert sources.flat_rank == 1
    comptime assert origins.flat_rank == 1
    comptime assert new.flat_rank == 2
    var j, k = divmod(global_idx.x, Int(new.dim[1]()))
    if j >= Int(new.dim[0]()):
        return
    if clear_new != 0 and origins[j] != KEEP:
        new[j, k] = 0.0
    else:
        new[j, k] = old[Int(sources[j]), k]


def split_kernel(
    origins: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    quats: ImmTileTensor[DTYPE, LayoutN4, ImmUnsafeUntrackedOrigin],
    means: MutTileTensor[DTYPE, LayoutN3, MutUnsafeUntrackedOrigin],
    log_scales: MutTileTensor[DTYPE, LayoutN3, MutUnsafeUntrackedOrigin],
    seed: Int32,
):
    """Move both halves to random points of the original, and shrink them."""
    comptime assert origins.flat_rank == 1
    comptime assert quats.flat_rank == 2
    comptime assert means.flat_rank == 2
    comptime assert log_scales.flat_rank == 2
    var g = global_idx.x
    if g >= Int(origins.dim[0]()) or origins[g] != SPLIT:
        return
    var random = NormalRandom(seed=UInt64(seed), offset=UInt64(g))
    var normal = random.step_normal()
    var offset = Vec3(
        normal[0] * exp(log_scales[g, 0]),
        normal[1] * exp(log_scales[g, 1]),
        normal[2] * exp(log_scales[g, 2]),
    )
    var quat = Vec4(quats[g, 0], quats[g, 1], quats[g, 2], quats[g, 3])
    offset = quat_to_rotmat(quat.unit_vector()) * offset
    comptime for k in range(3):
        means[g, k] += offset[k]
        log_scales[g, k] -= log(SPLIT_SHRINK)


def clamp_kernel(
    values: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    highest: Float32,
):
    comptime assert values.flat_rank == 1
    var i = global_idx.x
    if i < Int(values.dim[0]()):
        values[i] = min(values[i], highest)
