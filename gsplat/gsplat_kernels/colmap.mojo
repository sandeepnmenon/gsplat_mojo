"""Loads a COLMAP reconstruction: photos, their cameras and a point cloud.

A scene is a folder with `sparse/0/{cameras,images,points3D}.bin` and a folder
of JPEG or PNG photos, as COLMAP's `image_undistorter` writes it and as the usual
3DGS datasets are published:

    var scene = load_colmap("garden", images="images_4")
    var cameras = scene.views[0].cameras(ctx)
    var target = scene.views[0].target(ctx)

File formats: https://colmap.github.io/format.html
"""

from std.math import ceildiv, sqrt
from std.sys import size_of
from max.algorithm import parallelize
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import CDIM, DTYPE, TPB, LayoutN
from gsplat_kernels.image import load_image
from gsplat_kernels.model import Cameras
from gsplat_kernels.optim import upload

comptime MAX_PHOTO_SIZE = 1600  # pixels; more takes longer and gains little


@fieldwise_init
struct View(Copyable, Movable):
    """One photo and the camera that took it."""

    var name: String
    var width: Int
    var height: Int
    var viewmat: List[Float32]  # [4, 4], world to camera
    var k: List[Float32]  # [3, 3], in pixels
    var pixels: List[UInt8]  # [H, W, 3]

    def position(self) -> SIMD[DTYPE, 4]:
        """The camera's centre in the world, -R^T t; the last value is 0."""
        var centre = SIMD[DTYPE, 4](0.0)
        for i in range(3):
            for r in range(3):
                centre[i] -= self.viewmat[r * 4 + i] * self.viewmat[r * 4 + 3]
        return centre

    def cameras(self, ctx: DeviceContext) raises -> Cameras:
        return Cameras(
            1,
            self.width,
            self.height,
            upload(ctx, self.viewmat),
            upload(ctx, self.k),
        )

    def target(self, ctx: DeviceContext) raises -> DeviceBuffer[DTYPE]:
        """The photo on the device, [1, H, W, 3] with values in [0, 1].

        Photos stay on the host as bytes until needed, because a whole scene
        of them as floats can be larger than the device's memory.
        """
        var size = len(self.pixels)
        var bytes = upload(ctx, self.pixels)
        var target = ctx.enqueue_create_buffer[DTYPE](size)
        ctx.enqueue_function[bytes_to_float](
            TileTensor(bytes, row_major(size)).as_imm(),
            TileTensor(target, row_major(size)),
            grid_dim=ceildiv(size, TPB),
            block_dim=TPB,
        )
        return target^


@fieldwise_init
struct PointCloud(Copyable, Movable):
    var count: Int
    var positions: List[Float32]  # [N, 3]
    var colors: List[Float32]  # [N, 3], in [0, 1]


@fieldwise_init
struct Scene(Movable):
    var views: List[View]  # in order of file name
    var points: PointCloud

    def extent(self) -> Float32:
        """The scene's size: the largest distance of a camera from their
        average, plus 10%. Learning rates for positions scale with it."""
        var centre = SIMD[DTYPE, 4](0.0)
        for view in self.views:
            centre += view.position() / Float32(len(self.views))
        var radius: Float32 = 0.0
        for view in self.views:
            var d = view.position() - centre
            radius = max(radius, sqrt((d * d).reduce_add()))
        return 1.1 * radius


def load_colmap(
    path: String, images: String = "images", downscale: Int = 0
) raises -> Scene:
    """Load the scene in folder `path`, with photos from its folder `images`.

    The photos may be smaller than those COLMAP saw. `downscale` shrinks them
    further by averaging squares of that many pixels; 0 shrinks each just
    enough for its longer side to be at most MAX_PHOTO_SIZE.
    """
    if downscale < 0:
        raise Error("load_colmap: downscale must not be negative")
    var model = path + "/sparse/0/"
    var cameras = read_cameras(model + "cameras.bin")
    var views = read_images(model + "images.bin", cameras)
    var points = read_points(model + "points3D.bin")

    # Decode on every core. Errors cannot leave the loop, so they are noted.
    var errors = List[String](length=len(views), fill="")
    var views_ptr = views.unsafe_ptr()
    var errors_ptr = errors.unsafe_ptr()
    var folder = path + "/" + images + "/"

    def load(i: Int) {imm folder, var views_ptr, var errors_ptr, var downscale}:
        try:
            _load_photo(views_ptr.unsafe_offset(i)[], folder, downscale)
        except error:
            errors_ptr.unsafe_offset(i)[] = String(error)

    parallelize(load, len(views))
    for error in errors:
        if error.byte_length() > 0:
            raise Error(error)
    return Scene(views^, points^)


def _load_photo(mut view: View, folder: String, requested: Int) raises:
    """Fill in the pixels, and fit the camera to the photo's actual size."""
    var photo = load_image(folder + view.name)
    var downscale = requested
    if downscale == 0:
        downscale = ceildiv(max(photo.width, photo.height), MAX_PHOTO_SIZE)
    var width = photo.width // downscale
    var height = photo.height // downscale
    if width == 0 or height == 0:
        raise Error(t"{view.name}: too small for downscale {downscale}")
    var x_scale = Float32(photo.width) / Float32(view.width * downscale)
    var y_scale = Float32(photo.height) / Float32(view.height * downscale)
    for i in range(3):
        view.k[i] *= x_scale
        view.k[3 + i] *= y_scale
    view.width = width
    view.height = height
    if downscale == 1:
        view.pixels = photo.pixels.copy()
        return

    var area = downscale * downscale
    view.pixels = List[UInt8](capacity=width * height * CDIM)
    for y in range(height):
        for x in range(width):
            for c in range(CDIM):
                var total = area // 2  # to round to nearest
                for dy in range(downscale):
                    for dx in range(downscale):
                        var row = y * downscale + dy
                        var column = x * downscale + dx
                        total += Int(
                            photo.pixels[
                                (row * photo.width + column) * CDIM + c
                            ]
                        )
                view.pixels.append(UInt8(total // area))


# ---------------------------------------------------------------------------
# COLMAP's binary files.
# ---------------------------------------------------------------------------
struct BinaryFile(Movable):
    """Reads little-endian values one after another."""

    var path: String
    var data: List[UInt8]
    var position: Int

    def __init__(out self, path: String) raises:
        self.path = path
        self.position = 0
        with open(path, "r") as f:
            self.data = f.read_bytes()

    def skip(mut self, n_bytes: Int) raises:
        if n_bytes < 0 or n_bytes > len(self.data) - self.position:
            raise Error(t"{self.path}: file ends early")
        self.position += n_bytes

    def read[dtype: DType](mut self) raises -> Scalar[dtype]:
        var start = self.position
        self.skip(size_of[Scalar[dtype]]())
        return (
            self.data.unsafe_ptr()
            .unsafe_offset(start)
            .unsafe_bitcast[Scalar[dtype]]()
            .unsafe_load[alignment=1]()
        )

    def read_name(mut self) raises -> String:
        """Characters up to a zero byte."""
        var name: List[UInt8] = []
        while True:
            var byte = self.read[DType.uint8]()
            if byte == 0:
                return String(from_utf8=name)
            name.append(byte)


@fieldwise_init
struct ColmapCamera(Copyable, Movable):
    var width: Int
    var height: Int
    var k: List[Float32]  # [3, 3]


def read_cameras(path: String) raises -> Dict[Int32, ColmapCamera]:
    var file = BinaryFile(path)
    var cameras = Dict[Int32, ColmapCamera]()
    for _ in range(Int(file.read[DType.uint64]())):
        var id = file.read[DType.int32]()
        var model = file.read[DType.int32]()
        var width = Int(file.read[DType.uint64]())
        var height = Int(file.read[DType.uint64]())
        if model != 0 and model != 1:
            raise Error(
                "colmap: the photos have lens distortion; run COLMAP's"
                " image_undistorter and load its output"
            )
        var fx = Float32(file.read[DType.float64]())
        var fy = fx  # SIMPLE_PINHOLE has one focal length, PINHOLE has two
        if model == 1:
            fy = Float32(file.read[DType.float64]())
        var cx = Float32(file.read[DType.float64]())
        var cy = Float32(file.read[DType.float64]())
        cameras[id] = ColmapCamera(
            width, height, [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        )
    return cameras^


def read_images(
    path: String, cameras: Dict[Int32, ColmapCamera]
) raises -> List[View]:
    """Every view in order of file name, without its pixels."""
    var file = BinaryFile(path)
    var views: List[View] = []
    for _ in range(Int(file.read[DType.uint64]())):
        _ = file.read[DType.int32]()  # image id
        var w = file.read[DType.float64]()
        var x = file.read[DType.float64]()
        var y = file.read[DType.float64]()
        var z = file.read[DType.float64]()
        var tx = file.read[DType.float64]()
        var ty = file.read[DType.float64]()
        var tz = file.read[DType.float64]()
        var camera_id = file.read[DType.int32]()
        var name = file.read_name()
        # The 2D points COLMAP matched: x, y and a point id, 8 bytes each.
        file.skip(Int(file.read[DType.uint64]()) * 24)
        if camera_id not in cameras:
            raise Error(t"{path}: {name} has no camera")
        ref camera = cameras[camera_id]
        # fmt: off
        var viewmat: List[Float64] = [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), tx,
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), ty,
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), tz,
            0, 0, 0, 1,
        ]
        # fmt: on
        var view = View(
            name, camera.width, camera.height, [], camera.k.copy(), []
        )
        for value in viewmat:
            view.viewmat.append(Float32(value))
        views.append(view^)
    if len(views) == 0:
        raise Error(t"{path}: the reconstruction has no images")

    def by_name(a: View, b: View) -> Bool:
        return a.name < b.name

    sort(views, by_name)
    return views^


def read_points(path: String) raises -> PointCloud:
    var file = BinaryFile(path)
    var count = Int(file.read[DType.uint64]())
    var points = PointCloud(count, [], [])
    for _ in range(count):
        _ = file.read[DType.uint64]()  # point id
        for _ in range(3):
            points.positions.append(Float32(file.read[DType.float64]()))
        for _ in range(3):
            points.colors.append(Float32(file.read[DType.uint8]()) / 255.0)
        _ = file.read[DType.float64]()  # reprojection error
        # The images that see the point: two 4-byte ids each.
        file.skip(Int(file.read[DType.uint64]()) * 8)
    return points^


def bytes_to_float(
    bytes: ImmTileTensor[DType.uint8, LayoutN, ImmUnsafeUntrackedOrigin],
    floats: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    comptime assert bytes.flat_rank == 1
    comptime assert floats.flat_rank == 1
    var i = global_idx.x
    if i < Int(bytes.dim[0]()):
        floats[i] = Float32(bytes[i]) / 255.0
