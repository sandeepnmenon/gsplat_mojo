"""Serial float64 reference for EWA projection and compositing.

Written from the definitions with plain scalars: covariance R S^2 R^T, then
J Sigma J^T, then an explicit 2x2 inverse. It shares no code with the kernels,
which reach the same ellipse without forming a 3D covariance.
"""

from std.math import ceil, exp, pi, sqrt

from device_scene import Image
from scene import HostScene

comptime Matrix3 = SIMD[DType.float64, 16]  # row-major, lanes 0..8


struct RefScene(Copyable, Movable):
    """The gaussians in float64, so that one can be nudged by a tiny amount."""

    var means: List[Float64]
    var quats: List[Float64]
    var scales: List[Float64]
    var colors: List[Float64]
    var opacities: List[Float64]

    @implicit
    def __init__(out self, host: HostScene):
        self.means = widen(host.means)
        self.quats = widen(host.quats)
        self.scales = widen(host.scales)
        self.colors = widen(host.colors)
        self.opacities = widen(host.opacities)


def widen(values: List[Float32]) -> List[Float64]:
    var out = List[Float64](capacity=len(values))
    for value in values:
        out.append(Float64(value))
    return out^


@fieldwise_init
struct RefSplat(Copyable, Movable):
    """A gaussian projected to pixels, with its 2D covariance."""

    var x: Float64
    var y: Float64
    var z: Float64
    var var_x: Float64
    var cov_xy: Float64
    var var_y: Float64

    def falloff(self, px: Float64, py: Float64) -> Float64:
        var dx = px - self.x
        var dy = py - self.y
        var det = self.var_x * self.var_y - self.cov_xy * self.cov_xy
        var dist2 = (
            self.var_y * dx * dx
            - 2.0 * self.cov_xy * dx * dy
            + self.var_x * dy * dy
        ) / det
        return exp(-0.5 * dist2)


def _product(a: Matrix3, b: Matrix3, transpose_b: Bool) -> Matrix3:
    var out = Matrix3(0.0)
    for r in range(3):
        for c in range(3):
            for k in range(3):
                var entry = b[c * 3 + k] if transpose_b else b[k * 3 + c]
                out[r * 3 + c] += a[r * 3 + k] * entry
    return out


def project_splat(
    scene: RefScene,
    g: Int,
    view: List[Float32],
    ks: List[Float32],
    width: Int,
    height: Int,
) -> RefSplat:
    var x = scene.quats[g * 4]
    var y = scene.quats[g * 4 + 1]
    var z = scene.quats[g * 4 + 2]
    var w = scene.quats[g * 4 + 3]
    var length = sqrt(x * x + y * y + z * z + w * w)
    x /= length
    y /= length
    z /= length
    w /= length
    var rs = Matrix3(0.0)
    rs[0] = 1.0 - 2.0 * (y * y + z * z)
    rs[1] = 2.0 * (x * y - z * w)
    rs[2] = 2.0 * (x * z + y * w)
    rs[3] = 2.0 * (x * y + z * w)
    rs[4] = 1.0 - 2.0 * (x * x + z * z)
    rs[5] = 2.0 * (y * z - x * w)
    rs[6] = 2.0 * (x * z - y * w)
    rs[7] = 2.0 * (y * z + x * w)
    rs[8] = 1.0 - 2.0 * (x * x + y * y)
    var rot = Matrix3(0.0)
    var cam = SIMD[DType.float64, 4](0.0)
    for r in range(3):
        cam[r] = Float64(view[r * 4 + 3])
        for c in range(3):
            rs[r * 3 + c] *= scene.scales[g * 3 + c]
            rot[r * 3 + c] = Float64(view[r * 4 + c])
            cam[r] += rot[r * 3 + c] * scene.means[g * 3 + c]
    var cov_world = _product(rs, rs, True)
    var cov = _product(_product(rot, cov_world, False), rot, True)

    var fx = Float64(ks[0])
    var cx = Float64(ks[2])
    var fy = Float64(ks[4])
    var cy = Float64(ks[5])
    # The Jacobian follows the centre only to 30% of a half-image past the edge.
    var tx = cam[0] / cam[2]
    var ty = cam[1] / cam[2]
    var margin_x = 0.3 * 0.5 * Float64(width) / fx
    var margin_y = 0.3 * 0.5 * Float64(height) / fy
    var jx = max(tx, -cx / fx - margin_x)
    jx = min(jx, (Float64(width) - cx) / fx + margin_x)
    var jy = max(ty, -cy / fy - margin_y)
    jy = min(jy, (Float64(height) - cy) / fy + margin_y)
    var j00 = fx / cam[2]
    var j02 = -fx * jx / cam[2]
    var j11 = fy / cam[2]
    var j12 = -fy * jy / cam[2]
    return RefSplat(
        x=fx * tx + cx,
        y=fy * ty + cy,
        z=cam[2],
        var_x=j00 * j00 * cov[0]
        + 2.0 * j00 * j02 * cov[2]
        + j02 * j02 * cov[8]
        + 0.3,
        cov_xy=j00 * j11 * cov[1]
        + j00 * j12 * cov[2]
        + j02 * j11 * cov[7]
        + j02 * j12 * cov[8],
        var_y=j11 * j11 * cov[4]
        + 2.0 * j11 * j12 * cov[5]
        + j12 * j12 * cov[8]
        + 0.3,
    )


struct HostImage(Movable):
    """A float64 render, and which of its pixels a rounding error could flip.

    Compositing has two cutoffs: alpha below 1/255 is skipped, and a pixel stops
    at transmittance 1e-4. A pixel is `ambiguous` if it came so close to either
    that a float32 renderer may decide the other way.
    """

    var width: Int
    var height: Int
    var colors: List[Float64]
    var alphas: List[Float64]
    var ambiguous: List[Bool]
    var n_saturated: Int  # pixels that stopped before the end of the list
    var n_capped: Int  # contributions held at MAX_ALPHA

    def __init__(
        out self,
        scene: RefScene,
        view: List[Float32],
        ks: List[Float32],
        width: Int,
        height: Int,
        background: List[Float32],
    ):
        self.width = width
        self.height = height
        self.colors = List[Float64](length=width * height * 3, fill=0.0)
        self.alphas = List[Float64](length=width * height, fill=0.0)
        self.ambiguous = List[Bool](length=width * height, fill=False)
        self.n_saturated = 0
        self.n_capped = 0
        var transmittance = List[Float64](length=width * height, fill=1.0)
        var done = List[Bool](length=width * height, fill=False)

        var splats: List[RefSplat] = []
        var order: List[UInt64] = []
        for g in range(len(scene.opacities)):
            splats.append(project_splat(scene, g, view, ks, width, height))
            # Depth in float32, ties by index. Splats closer together than its
            # rounding error have no right order, only the renderer's.
            var z = view[8] * Float32(scene.means[g * 3])
            z += view[9] * Float32(scene.means[g * 3 + 1])
            z += view[10] * Float32(scene.means[g * 3 + 2])
            z += view[11]
            if z >= 0.2:
                order.append(
                    (UInt64(z.to_bits[DType.uint32]()) << 32) | UInt64(g)
                )
        sort(order)

        for key in order:
            var g = Int(key & 0xFFFFFFFF)
            ref splat = splats[g]
            var opacity = scene.opacities[g]
            # Wider than the 3.33 sigma at which opacity 1 reaches 1/255.
            var rx = 3.6 * sqrt(splat.var_x) + 1.0
            var ry = 3.6 * sqrt(splat.var_y) + 1.0
            var x0 = Int((splat.x - rx).clamp(0.0, Float64(width)))
            var x1 = Int(ceil(splat.x + rx).clamp(0.0, Float64(width)))
            var y0 = Int((splat.y - ry).clamp(0.0, Float64(height)))
            var y1 = Int(ceil(splat.y + ry).clamp(0.0, Float64(height)))
            for y in range(y0, y1):
                for x in range(x0, x1):
                    var p = y * width + x
                    if done[p]:
                        continue
                    var alpha = opacity * splat.falloff(
                        Float64(x) + 0.5, Float64(y) + 0.5
                    )
                    if abs(alpha * 255.0 - 1.0) < 1e-3:
                        self.ambiguous[p] = True
                    if alpha < 1.0 / 255.0:
                        continue
                    self.n_capped += Int(alpha > 0.99)
                    alpha = min(alpha, 0.99)
                    var next = transmittance[p] * (1.0 - alpha)
                    if abs(next * 1e4 - 1.0) < 1e-2:
                        self.ambiguous[p] = True
                    if next <= 1e-4:
                        done[p] = True
                        self.n_saturated += 1
                        continue
                    for k in range(3):
                        self.colors[p * 3 + k] += (
                            alpha * transmittance[p] * scene.colors[g * 3 + k]
                        )
                    transmittance[p] = next
        for p in range(width * height):
            self.alphas[p] = 1.0 - transmittance[p]
            for k in range(3):
                self.colors[p * 3 + k] += transmittance[p] * Float64(
                    background[k]
                )

    def check(self, name: String, image: Image, tolerance: Float64) raises:
        """Raise unless the first camera of `image` matches at every pixel.

        An ambiguous pixel may be off by one skipped or extra gaussian: 1/255
        at the alpha cutoff, and the 1% left before saturation at the other.
        """
        var worst: Float64 = 0.0
        var worst_ambiguous: Float64 = 0.0
        var n_ambiguous = 0
        var n_off = 0
        var lit = 0
        for p in range(self.width * self.height):
            var error = abs(Float64(image.alphas[p]) - self.alphas[p])
            for k in range(3):
                error = max(
                    error,
                    abs(
                        Float64(image.colors[p * 3 + k])
                        - self.colors[p * 3 + k]
                    ),
                )
            lit += Int(self.alphas[p] > 0.0)
            if self.ambiguous[p]:
                n_ambiguous += 1
                worst_ambiguous = max(worst_ambiguous, error)
            else:
                worst = max(worst, error)
                n_off += Int(error > tolerance)
        print(
            t"  {name}: {lit} px lit | max error {Float32(worst)} |"
            t" {n_ambiguous} px on a cutoff, max error"
            t" {Float32(worst_ambiguous)}"
        )
        if lit == 0:
            raise Error(t"FAIL: {name}: the reference image is empty")
        if n_off > 0 or worst_ambiguous > 0.011:
            raise Error(t"FAIL: {name}: {n_off} pixels over {tolerance}")


def reference_sh(
    sh: List[Float64],
    first: Int,
    degree: Int,
    direction: SIMD[DType.float64, 4],
    channel: Int,
) -> Float64:
    """One colour channel seen along `direction`, which need not be unit.

    `sh[first + 3 * i + channel]` is coefficient i. The constants come from
    their closed forms, where the kernel has decimal literals.
    """
    var d = direction / sqrt((direction * direction).reduce_add())
    var x = d[0]
    var y = d[1]
    var z = d[2]
    var basis: List[Float64] = [
        0.5 * sqrt(1.0 / pi),
        -0.5 * sqrt(3.0 / pi) * y,
        0.5 * sqrt(3.0 / pi) * z,
        -0.5 * sqrt(3.0 / pi) * x,
        0.5 * sqrt(15.0 / pi) * x * y,
        -0.5 * sqrt(15.0 / pi) * y * z,
        0.25 * sqrt(5.0 / pi) * (2.0 * z * z - x * x - y * y),
        -0.5 * sqrt(15.0 / pi) * x * z,
        0.25 * sqrt(15.0 / pi) * (x * x - y * y),
        -0.25 * sqrt(35.0 / (2.0 * pi)) * y * (3.0 * x * x - y * y),
        0.5 * sqrt(105.0 / pi) * x * y * z,
        -0.25 * sqrt(21.0 / (2.0 * pi)) * y * (4.0 * z * z - x * x - y * y),
        0.25 * sqrt(7.0 / pi) * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y),
        -0.25 * sqrt(21.0 / (2.0 * pi)) * x * (4.0 * z * z - x * x - y * y),
        0.25 * sqrt(105.0 / pi) * z * (x * x - y * y),
        -0.25 * sqrt(35.0 / (2.0 * pi)) * x * (x * x - 3.0 * y * y),
    ]
    var value: Float64 = 0.5
    for i in range((degree + 1) * (degree + 1)):
        value += basis[i] * sh[first + 3 * i + channel]
    return max(value, 0.0)
