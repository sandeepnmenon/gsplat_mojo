"""Self-checking test for loading a COLMAP scene and starting from its points.

Writes a small reconstruction in COLMAP's binary format, with poses and sizes
whose loaded form is known, and checks the views, the point cloud and the
gaussians made from it.
"""

from std.math import exp, log, sqrt
from std.os import makedirs
from std.sys import size_of
from std.tempfile import TemporaryDirectory
from max.gpu.host import DeviceContext

from gsplat_kernels.colmap import Scene, load_colmap
from gsplat_kernels.image import load_image
from gsplat_kernels.model import GaussianModel
from gsplat_kernels.spherical_harmonics import SH_C0
from scene import rnd

comptime DATA = "tests/data/"
comptime N_POINTS = 700
comptime HALF = 0.7071067811865476  # sin and cos of 45 degrees


struct Writer(Movable):
    """Little-endian values, one after another."""

    var data: List[UInt8]

    def __init__(out self):
        self.data = []

    def add[dtype: DType](mut self, value: Scalar[dtype]):
        var one = [value]
        var bytes = one.unsafe_ptr().unsafe_bitcast[UInt8]()
        for i in range(size_of[Scalar[dtype]]()):
            self.data.append(bytes.unsafe_offset(i)[])

    def add_all(mut self, values: List[Float64]):
        for value in values:
            self.add(value)

    def add_text(mut self, text: String):
        self.data.extend(text.as_bytes())
        self.data.append(0)

    def save(self, path: String) raises:
        with open(path, "w") as f:
            f.write_bytes(self.data)


def write_cameras(path: String, model_of_second: Int32) raises:
    var file = Writer()
    file.add(UInt64(2))
    # SIMPLE_PINHOLE: focal length and centre. Twice the size of the photos.
    file.add(Int32(7))
    file.add(Int32(0))
    file.add(UInt64(90))
    file.add(UInt64(70))
    file.add_all([80.0, 45.0, 35.0])
    # PINHOLE: two focal lengths and centre. The size of the photo.
    file.add(Int32(3))
    file.add(model_of_second)
    file.add(UInt64(45))
    file.add(UInt64(35))
    file.add_all([50.0, 60.0, 22.0, 18.0])
    file.save(path)


def write_images(path: String) raises:
    var file = Writer()
    file.add(UInt64(3))
    # Out of order. Rotation (w, x, y, z), translation, camera, name, matches.
    file.add(Int32(1))
    file.add_all([HALF, 0.0, 0.0, HALF, 1.0, 2.0, 3.0])  # 90 degrees about z
    file.add(Int32(3))
    file.add_text("c.jpg")
    file.add(UInt64(2))
    for _ in range(6):
        file.add(Int64(-1))
    file.add(Int32(2))
    file.add_all([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    file.add(Int32(7))
    file.add_text("a.jpg")
    file.add(UInt64(0))
    file.add(Int32(9))
    file.add_all([HALF, HALF, 0.0, 0.0, 0.0, 0.0, 4.0])  # 90 degrees about x
    file.add(Int32(7))
    file.add_text("b.jpg")
    file.add(UInt64(1))
    for _ in range(3):
        file.add(Int64(5))
    file.save(path)


def point(i: Int, axis: Int) -> Float64:
    # The first two are in the same place.
    return Float64(rnd(max(i, 1), axis)) * 4.0 - 2.0


def write_points(path: String) raises:
    var file = Writer()
    file.add(UInt64(N_POINTS))
    for i in range(N_POINTS):
        file.add(UInt64(1000 - i))
        file.add_all([point(i, 0), point(i, 1), point(i, 2)])
        for c in range(3):
            file.add(UInt8((i * 7 + c * 50) % 256))
        file.add(Float64(0.5))
        file.add(UInt64(i % 4))
        for _ in range(i % 4):
            file.add(Int32(1))
            file.add(Int32(2))
    file.save(path)


def check_close(
    what: String, got: List[Float32], expected: List[Float64]
) raises:
    if len(got) != len(expected):
        raise Error(t"{what}: {len(got)} values, expected {len(expected)}")
    for i in range(len(got)):
        if not abs(Float64(got[i]) - expected[i]) <= 1e-5:
            raise Error(t"{what}: value {i} is {got[i]}, not {expected[i]}")


def check_views(ctx: DeviceContext, scene: Scene) raises:
    if len(scene.views) != 3:
        raise Error("expected three views")
    ref a = scene.views[0]
    ref b = scene.views[1]
    ref c = scene.views[2]
    if a.name != "a.jpg" or b.name != "b.jpg" or c.name != "c.jpg":
        raise Error("the views are not in order of name")
    # fmt: off
    check_close("pose a", a.viewmat, [
        1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0,
    ])
    check_close("pose b", b.viewmat, [
        1.0, 0.0, 0.0, 0.0,  0.0, 0.0, -1.0, 0.0,
        0.0, 1.0, 0.0, 4.0,  0.0, 0.0, 0.0, 1.0,
    ])
    check_close("pose c", c.viewmat, [
        0.0, -1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 2.0,
        0.0, 0.0, 1.0, 3.0,  0.0, 0.0, 0.0, 1.0,
    ])
    # fmt: on
    # Half the size COLMAP saw, so half the focal length and centre.
    check_close(
        "lens a", a.k, [40.0, 0.0, 22.5, 0.0, 40.0, 17.5, 0.0, 0.0, 1.0]
    )
    check_close(
        "lens c", c.k, [50.0, 0.0, 22.0, 0.0, 60.0, 18.0, 0.0, 0.0, 1.0]
    )

    var position = c.position()
    check_close(
        "position c", [position[0], position[1], position[2]], [-2.0, 1.0, -3.0]
    )
    # Centres (0, 0, 0), (0, -4, 0) and (-2, 1, -3); their average is
    # (-2/3, -1, -1), and b is the farthest from it.
    var farthest = max(sqrt(4.0 / 9.0 + 9.0 + 1.0), sqrt(16.0 / 9.0 + 8.0))
    check_close("extent", [scene.extent()], [1.1 * farthest])

    # The photo reaches the device unchanged.
    var target = a.target(ctx)
    var photo = load_image(DATA + "halved_colour.jpg")
    var cameras = a.cameras(ctx)
    if (
        cameras.width != 45
        or cameras.height != 35
        or len(target) != len(photo.pixels)
    ):
        raise Error("the photo has the wrong size")
    with target.map_to_host() as host:
        for i in range(len(target)):
            var expected = Float32(photo.pixels[i]) / 255.0
            if not abs(host[i] - expected) < 1e-6:
                raise Error(t"target: value {i} is {host[i]}, not {expected}")
    print("views: names, poses, lenses and pixels are right")


def check_downscale(folder: String, full: Scene) raises:
    """Shrunk 4 times: 11 x 8 pixels, without the last column and 3 rows."""
    var scene = load_colmap(folder, images="photos", downscale=4)
    ref view = scene.views[2]
    ref large = full.views[2]
    if view.width != 11 or view.height != 8:
        raise Error(t"downscale: {view.width} x {view.height}")
    check_close(
        "downscaled lens",
        view.k,
        [12.5, 0.0, 5.5, 0.0, 15.0, 4.5, 0.0, 0.0, 1.0],
    )
    for y in range(8):
        for x in range(11):
            for c in range(3):
                var total = 0.0
                for i in range(16):
                    var row = y * 4 + i // 4
                    var column = x * 4 + i % 4
                    total += Float64(
                        large.pixels[(row * large.width + column) * 3 + c]
                    )
                var got = Float64(view.pixels[(y * 11 + x) * 3 + c])
                if not abs(got - total / 16.0) <= 0.5:
                    raise Error(t"downscale: pixel {x}, {y} is {got}")
    print("downscale: every pixel is the average of its square")


def check_model(ctx: DeviceContext, scene: Scene) raises:
    ref points = scene.points
    if points.count != N_POINTS:
        raise Error(t"{points.count} points")
    var positions: List[Float64] = []
    var colors: List[Float64] = []
    for i in range(N_POINTS):
        for k in range(3):
            positions.append(point(i, k))
            colors.append(Float64((i * 7 + k * 50) % 256) / 255.0)
    check_close("positions", points.positions, positions)
    check_close("colours", points.colors, colors)

    var model = GaussianModel.from_points(
        ctx, points.positions, points.colors, max_sh_degree=2
    )
    with model.log_scales.data.map_to_host() as log_scales:
        for g in range(N_POINTS):
            var nearest: List[Float64] = [1e9, 1e9, 1e9]
            for j in range(N_POINTS):
                var squared = 0.0
                for k in range(3):
                    squared += (
                        positions[g * 3 + k] - positions[j * 3 + k]
                    ) ** 2
                if j != g and squared < nearest[2]:
                    nearest[2] = squared
                    sort(nearest)
            var expected = 0.5 * log(
                (nearest[0] + nearest[1] + nearest[2]) / 3.0
            )
            for k in range(3):
                if not abs(Float64(log_scales[g * 3 + k]) - expected) < 1e-4:
                    raise Error(t"scale of gaussian {g} is wrong")
    with model.sh.data.map_to_host() as sh:
        if len(sh) != N_POINTS * 9 * 3:
            raise Error("wrong number of colour coefficients")
        for i in range(len(sh)):
            var expected = 0.0
            if i % 27 < 3:
                expected = (colors[i // 27 * 3 + i % 27] - 0.5) / Float64(SH_C0)
            if not abs(Float64(sh[i]) - expected) < 1e-5:
                raise Error(t"colour coefficient {i} is wrong")
    with model.logit_opacities.data.map_to_host() as logits:
        for logit in logits.as_span():
            if not abs(1.0 / (1.0 + exp(-logit)) - 0.1) < 1e-6:
                raise Error("an opacity is not 0.1")
    print("gaussians: sizes match a serial neighbour search")


def check_error(folder: String, images: String, expected: String) raises:
    try:
        _ = load_colmap(folder, images=images)
    except error:
        if expected in String(error):
            return
        raise Error(t"unexpected message: {error}")
    raise Error(t"no error where one about '{expected}' is due")


def main() raises:
    var ctx = DeviceContext()
    with TemporaryDirectory() as folder:
        var sparse = folder + "/sparse/0/"
        makedirs(sparse)
        makedirs(folder + "/photos")
        write_cameras(sparse + "cameras.bin", model_of_second=1)
        write_images(sparse + "images.bin")
        write_points(sparse + "points3D.bin")
        for names in [
            ("a.jpg", "halved_colour.jpg"),
            ("b.jpg", "colour.png"),
            ("c.jpg", "halved_colour.jpg"),
        ]:
            with open(folder + "/photos/" + names[0], "w") as f:
                with open(String(DATA) + names[1], "r") as source:
                    f.write_bytes(source.read_bytes())

        var scene = load_colmap(folder, images="photos")
        check_views(ctx, scene)
        check_downscale(folder, scene)
        check_model(ctx, scene)

        check_error(folder, "missing", "missing/a.jpg")
        write_cameras(sparse + "cameras.bin", model_of_second=4)
        check_error(folder, "photos", "image_undistorter")
        with open(sparse + "cameras.bin", "w") as f:
            f.write_bytes(List[UInt8](length=20, fill=1))
        check_error(folder, "photos", "ends early")
    print("PASS: the COLMAP scene loads as written")
