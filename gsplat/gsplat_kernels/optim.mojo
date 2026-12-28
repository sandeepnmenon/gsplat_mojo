"""Parameters and the Adam optimizer, after `torch.optim`.

    var optimizer = Adam(ctx, [ParamGroup(means, lr=1.6e-4)], eps=1e-15)
    optimizer.zero_grad()
    ...  # add to means.grad
    optimizer.step(ctx)
"""

from std.math import ceildiv, exp, log, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import DTYPE, TPB, LayoutN


struct Parameter(Copyable, Movable):
    """A tensor to train and its gradient, as in `torch.nn.Parameter`.

    A copy refers to the same two buffers, so a model and its optimizer can
    both hold one.
    """

    var data: DeviceBuffer[DTYPE]
    var grad: DeviceBuffer[DTYPE]

    def __init__(
        out self, data: DeviceBuffer[DTYPE], grad: DeviceBuffer[DTYPE]
    ):
        self.data = data.copy()
        self.grad = grad.copy()

    def __init__(out self, ctx: DeviceContext, values: List[Float32]) raises:
        self.data = upload(ctx, values)
        self.grad = zeros_like(ctx, self.data)

    def __init__(out self, ctx: DeviceContext, size: Int) raises:
        """Values to be filled in, and a zero gradient."""
        self.data = ctx.enqueue_create_buffer[DTYPE](size)
        self.grad = zeros_like(ctx, self.data)


def upload[
    dtype: DType
](ctx: DeviceContext, values: List[Scalar[dtype]]) raises -> DeviceBuffer[
    dtype
]:
    var buf = ctx.enqueue_create_buffer[dtype](len(values))
    ctx.enqueue_copy(buf, values.unsafe_ptr())
    ctx.synchronize()
    return buf^


def zeros_like(
    ctx: DeviceContext, buf: DeviceBuffer[DTYPE]
) raises -> DeviceBuffer[DTYPE]:
    var zeros = ctx.enqueue_create_buffer[DTYPE](len(buf))
    zeros.enqueue_fill(0.0)
    return zeros^


struct ParamGroup(Copyable, Movable):
    """A parameter and its learning rate, which may change between steps.

    The first `n_first` of every `row_size` values can have a different rate
    from the rest.
    """

    var param: Parameter
    var lr: Float64
    var row_size: Int
    var n_first: Int
    var lr_rest: Float64

    def __init__(out self, param: Parameter, lr: Float64):
        self = Self(param, lr, row_size=1, n_first=1, lr_rest=lr)

    def __init__(
        out self,
        param: Parameter,
        lr: Float64,
        *,
        row_size: Int,
        n_first: Int,
        lr_rest: Float64,
    ):
        self.param = param.copy()
        self.lr = lr
        self.row_size = row_size
        self.n_first = n_first
        self.lr_rest = lr_rest


struct Adam(Movable):
    """`torch.optim.Adam`, with one parameter per group."""

    var param_groups: List[ParamGroup]
    var betas: Tuple[Float64, Float64]
    var eps: Float64
    var step_count: Int
    var exp_avg: List[DeviceBuffer[DTYPE]]
    var exp_avg_sq: List[DeviceBuffer[DTYPE]]

    def __init__(
        out self,
        ctx: DeviceContext,
        var param_groups: List[ParamGroup],
        betas: Tuple[Float64, Float64] = (0.9, 0.999),
        eps: Float64 = 1e-8,
    ) raises:
        self.betas = betas
        self.eps = eps
        self.step_count = 0
        self.exp_avg = []
        self.exp_avg_sq = []
        for group in param_groups:
            self.exp_avg.append(zeros_like(ctx, group.param.data))
            self.exp_avg_sq.append(zeros_like(ctx, group.param.data))
        self.param_groups = param_groups^

    def index_of(self, param: Parameter) raises -> Int:
        """The group that trains exactly this parameter."""
        for i in range(len(self.param_groups)):
            if (
                self.param_groups[i].param.data.unsafe_ptr()
                == param.data.unsafe_ptr()
            ):
                return i
        raise Error("Adam: this parameter is not being optimized")

    def zero_grad(self) raises:
        for group in self.param_groups:
            group.param.grad.enqueue_fill(0.0)

    def step(mut self, ctx: DeviceContext) raises:
        """Enqueue one update of every parameter from its gradient."""
        self.step_count += 1
        var beta1, beta2 = self.betas
        var bias_correction1 = 1.0 - beta1**self.step_count
        var bias_correction2 = 1.0 - beta2**self.step_count
        for i in range(len(self.param_groups)):
            ref group = self.param_groups[i]
            var size = len(group.param.data)
            ctx.enqueue_function[adam_update](
                TileTensor(group.param.data, row_major(size)),
                TileTensor(group.param.grad, row_major(size)).as_imm(),
                TileTensor(self.exp_avg[i], row_major(size)),
                TileTensor(self.exp_avg_sq[i], row_major(size)),
                Float32(1.0 - beta1),
                Float32(1.0 - beta2),
                Float32(group.lr / bias_correction1),
                Float32(group.lr_rest / bias_correction1),
                Int32(group.row_size),
                Int32(group.n_first),
                Float32(sqrt(bias_correction2)),
                Float32(self.eps),
                grid_dim=ceildiv(size, TPB),
                block_dim=TPB,
            )


def adam_update(
    param: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    grad: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    exp_avg: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    exp_avg_sq: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    one_minus_beta1: Float32,
    one_minus_beta2: Float32,
    step_size: Float32,
    step_size_rest: Float32,
    row_size: Int32,
    n_first: Int32,
    bias_correction2_sqrt: Float32,
    eps: Float32,
):
    comptime assert param.flat_rank == 1
    comptime assert grad.flat_rank == 1
    comptime assert exp_avg.flat_rank == 1
    comptime assert exp_avg_sq.flat_rank == 1
    var i = global_idx.x
    if i >= Int(param.dim[0]()):
        return
    var g: Float32 = grad[i]
    # Moving averages. 1 - beta comes from the host because float32 loses
    # digits in that subtraction.
    exp_avg[i] += one_minus_beta1 * (g - exp_avg[i])
    exp_avg_sq[i] += one_minus_beta2 * (g * g - exp_avg_sq[i])
    var m: Float32 = exp_avg[i]
    var v: Float32 = exp_avg_sq[i]
    var size = step_size if Int32(i) % row_size < n_first else step_size_rest
    param[i] -= size * m / (sqrt(v) / bias_correction2_sqrt + eps)


def exponential_lr(
    step: Int, lr_init: Float64, lr_final: Float64, max_steps: Int
) -> Float64:
    """Decay from `lr_init` to `lr_final` by the same factor every step."""
    var t = min(Float64(step) / Float64(max_steps), 1.0)
    return exp((1.0 - t) * log(lr_init) + t * log(lr_final))
