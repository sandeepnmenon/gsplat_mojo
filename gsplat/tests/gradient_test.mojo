"""Check every gradient of the backward pass against finite differences.

The loss is a fixed random weighting of the image's colours and coverage. Its
true gradient comes from nudging one parameter at a time and rendering again
with the float64 renderer in `refmath.mojo`, which shares no code with the
kernels. Float64 is what makes this sharp: in float32 the rounding of the image
would hide the difference.

Pixels close to a compositing cutoff get zero weight. The image jumps there, so
a finite difference would measure the jump.

  1. ordinary, stretched and barely visible gaussians, seen by two cameras
  2. tiles holding more gaussians than one shared-memory batch, some of whose
     pixels saturate part of the way through
  3. gaussians that strain the projection: beyond the point where the Jacobian
     stops following, long and thin, and at the opacity cap
"""

from std.sys import has_accelerator
from max.gpu.host import DeviceContext

from device_scene import DeviceScene
from gsplat_kernels.config import BLOCK_SIZE
from gsplat_kernels.vec import Vec3, Vec4
from refmath import HostImage, RefScene
from scene import HostScene, intrinsics, rnd

comptime WIDTH = 72
comptime HEIGHT = 52  # neither side is a whole number of tiles
comptime FOCAL: Float32 = 60.0
comptime STEP: Float64 = 1e-6
# Allowed error: a part of the largest gradient of its kind, for the rounding of
# a sum over many pixels, plus a part of the gradient's own size.
comptime TOL_LARGEST: Float64 = 2e-5
comptime TOL_OWN: Float64 = 2e-4


def pixel_weight(i: Int, salt: Int) -> Float32:
    return 2.0 * rnd(i, salt) - 1.0


def scattered(mut scene: HostScene, g: Int, size: Float32, opacity: Float32):
    """A rotated, stretched gaussian somewhere in view."""
    var z = 2.0 + 2.0 * rnd(g, 1)
    scene.add(
        Vec3((rnd(g, 2) - 0.5) * z * 1.1, (rnd(g, 3) - 0.5) * z * 0.8, z),
        Vec4(rnd(g, 4) - 0.5, rnd(g, 5) - 0.5, rnd(g, 6) - 0.5, rnd(g, 7)),
        size * z * Vec3(0.3 + rnd(g, 8), 0.3 + rnd(g, 9), 0.3 + rnd(g, 10)),
        opacity,
        Vec3(rnd(g, 11), rnd(g, 12), rnd(g, 13)),
    )
    # Quaternions are normalized by the renderer; give it some work.
    for k in range(4):
        scene.quats[g * 4 + k] *= 0.5 + 2.0 * rnd(g, 14)


struct Loss(Movable):
    """The weighted sum of every camera's pixels, and its true gradient."""

    var views: List[List[Float32]]
    var ks: List[Float32]
    var weights: List[Float32]  # [C, H, W, 3]
    var alpha_weights: List[Float32]  # [C, H, W]
    var n_saturated: Int
    var n_capped: Int

    def __init__(
        out self,
        scene: RefScene,
        var views: List[List[Float32]],
        ks: List[Float32],
    ):
        self.views = views^
        self.ks = ks.copy()
        self.weights = []
        self.alpha_weights = []
        self.n_saturated = 0
        self.n_capped = 0
        for view in self.views:
            var image = HostImage(
                scene, view, self.ks, WIDTH, HEIGHT, [0.0, 0.0, 0.0]
            )
            self.n_saturated += image.n_saturated
            self.n_capped += image.n_capped
            for p in range(WIDTH * HEIGHT):
                var keep = Float32(0.0 if image.ambiguous[p] else 1.0)
                var i = len(self.alpha_weights)
                self.alpha_weights.append(keep * pixel_weight(i, 20))
                for k in range(3):
                    self.weights.append(keep * pixel_weight(i, 21 + k))

    def value(self, scene: RefScene) -> Float64:
        var total: Float64 = 0.0
        var i = 0
        for view in self.views:
            var image = HostImage(
                scene, view, self.ks, WIDTH, HEIGHT, [0.0, 0.0, 0.0]
            )
            for p in range(WIDTH * HEIGHT):
                total += Float64(self.alpha_weights[i]) * image.alphas[p]
                for k in range(3):
                    total += (
                        Float64(self.weights[i * 3 + k])
                        * image.colors[p * 3 + k]
                    )
                i += 1
        return total


struct Comparison(Movable):
    """Errors of one kind of parameter, relative to its largest gradient."""

    var name: String
    var got: List[Float64]
    var want: List[Float64]

    def __init__(out self, name: String):
        self.name = name
        self.got = []
        self.want = []

    def report(self) -> Bool:
        var scale: Float64 = 0.0
        for value in self.want:
            scale = max(scale, abs(value))
        var worst: Float64 = 0.0
        var worst_share: Float64 = 0.0
        for i in range(len(self.want)):
            var error = abs(self.got[i] - self.want[i])
            worst = max(worst, error / scale)
            worst_share = max(
                worst_share,
                error / (TOL_LARGEST * scale + TOL_OWN * abs(self.want[i])),
            )
        print(
            t"    {self.name}: largest {Float32(scale)} | max error"
            t" {Float32(worst)} of that | {Float32(worst_share)} of tolerance"
        )
        return scale > 0.0 and worst_share <= 1.0


def nudge(
    loss: Loss, mut scene: RefScene, kind: Int, index: Int, step: Float64
) -> Float64:
    """The loss with one parameter moved by `step`, then put back."""
    if kind == 0:
        scene.means[index] += step
    elif kind == 1:
        scene.quats[index] += step
    elif kind == 2:
        scene.scales[index] += step
    elif kind == 3:
        scene.colors[index] += step
    else:
        scene.opacities[index] += step
    var value = loss.value(scene)
    if kind == 0:
        scene.means[index] -= step
    elif kind == 1:
        scene.quats[index] -= step
    elif kind == 2:
        scene.scales[index] -= step
    elif kind == 3:
        scene.colors[index] -= step
    else:
        scene.opacities[index] -= step
    return value


def check(
    ctx: DeviceContext,
    name: String,
    host: HostScene,
    var views: List[List[Float32]],
    sampled: List[Int],
) raises -> Tuple[Int, Int, Int]:
    """Compare every parameter of the `sampled` gaussians.

    Returns what the scene exercised: the longest tile list, how many pixels
    saturated, and how many contributions were at the opacity cap.
    """
    var scene = RefScene(host)
    var ks = intrinsics(FOCAL, 0.5 * WIDTH + 1.3, 0.5 * HEIGHT - 0.7)
    var flat_views: List[Float32] = []
    var flat_ks: List[Float32] = []
    for view in views:
        flat_views.extend(view.copy())
        flat_ks.extend(ks.copy())
    var loss = Loss(scene, views^, ks)
    var device = DeviceScene(ctx, host, flat_views, flat_ks)
    var grads = device.gradients(
        ctx, WIDTH, HEIGHT, loss.weights, loss.alpha_weights
    )

    var longest = 0
    with device.bin(ctx, WIDTH, HEIGHT).tile_offsets.map_to_host() as offsets:
        for t in range(len(offsets) - 1):
            longest = max(longest, Int(offsets[t + 1] - offsets[t]))
    print(
        t"  {name}: {len(host.opacities)} gaussians, {len(sampled)} checked |"
        t" up to {longest} per tile, {loss.n_saturated} px saturated,"
        t" {loss.n_capped} at the opacity cap"
    )
    var ok = True
    var names: List[String] = [
        "mean",
        "quaternion",
        "scale",
        "colour",
        "opacity",
    ]
    var widths: List[Int] = [3, 4, 3, 3, 1]
    for kind in range(5):
        var comparison = Comparison(names[kind])
        for g in sampled:
            for k in range(widths[kind]):
                var index = g * widths[kind] + k
                # In proportion to a scale, which can be very small.
                var step = STEP
                if kind == 2:
                    step *= scene.scales[index]
                comparison.want.append(
                    (
                        nudge(loss, scene, kind, index, step)
                        - nudge(loss, scene, kind, index, -step)
                    )
                    / (2.0 * step)
                )
                comparison.got.append(grads.get(kind, index))
        ok = comparison.report() and ok
    if not ok:
        raise Error(t"FAIL: {name}: a gradient is out of tolerance")
    return (longest, loss.n_saturated, loss.n_capped)


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()
    var identity: List[Float32] = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    # Turned 0.3 rad about y, then 0.2 about x, and moved.
    var turned: List[Float32] = [
        0.95533649,
        0.0,
        0.29552021,
        -0.6,
        0.05871080,
        0.98006658,
        -0.18979606,
        0.4,
        -0.28962948,
        0.19866933,
        0.93629336,
        0.5,
        0.0,
        0.0,
        0.0,
        1.0,
    ]

    var few = HostScene()
    var all_few: List[Int] = []
    for g in range(24):
        scattered(few, g, 0.06, 0.2 + 0.7 * rnd(g, 15))
        all_few.append(g)
    _ = check(
        ctx, "two cameras", few, [identity.copy(), turned.copy()], all_few
    )

    var many = HostScene()
    var some: List[Int] = []
    for g in range(1800):
        # The left half is faint enough to be seen through, the right is not.
        scattered(many, g, 0.05, 0.01 + 0.03 * rnd(g, 15))
        if many.means[g * 3] > 0.0:
            many.opacities[g] *= 10.0
        if g % 150 == 0:
            some.append(g)
    var longest, saturated, _ = check(
        ctx, "several batches", many, [identity.copy()], some
    )
    if longest <= 2 * BLOCK_SIZE or saturated == 0:
        raise Error("FAIL: the scene is not crowded enough to be a test")

    var hard = HostScene()
    var white = Vec3(0.9, 0.8, 0.7)
    hard.add_isotropic(Vec3(-2.4, 0.1, 2.0), 0.7, 0.6, white)
    hard.add_isotropic(Vec3(0.2, 2.1, 2.1), 0.8, 0.5, white)
    hard.add(
        Vec3(0.1, 0.1, 4.0),
        Vec4(0.12, 0.05, 0.2571, 0.9576),
        Vec3(1.5, 0.002, 0.003),
        0.95,
        white,
    )
    hard.add_isotropic(Vec3(0.5, -0.3, 2.5), 0.4, 1.0, white)
    scattered(hard, 4, 0.1, 0.7)
    var _, _, capped = check(
        ctx, "hard cases", hard, [identity.copy()], [0, 1, 2, 3, 4]
    )
    if capped == 0:
        raise Error("FAIL: no gaussian reached the opacity cap")

    print("PASS: every gradient matches finite differences")
