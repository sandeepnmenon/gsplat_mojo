"""Self-checking test for loading, rendering and saving PLY files.

Writes the procedural scene from `sample_scene.mojo` as a PLY and loads it. The
values must be those it was made from, and the render must match the float64
renderer in `refmath.mojo` at every pixel. Saving and loading again must change
nothing, and files that are not splats must raise an error.
"""

from std.math import exp, sqrt
from std.tempfile import TemporaryDirectory
from max.gpu.host import DeviceContext

from gsplat_kernels.config import CDIM
from gsplat_kernels.model import Cameras, GaussianModel
from gsplat_kernels.ply import load_ply, save_ply
from gsplat_kernels.vec import Vec3
from device_scene import Image
from refmath import HostImage
from sample_scene import (
    N_SAMPLE,
    SH_C0,
    sample_point,
    sample_rest,
    write_sample_ply,
)
from scene import HostScene

comptime WIDTH = 1024
comptime HEIGHT = 768
comptime SAMPLE_PATH = "../sample_scene.ply"  # kept, to try `render` on


def check_loaded(model: GaussianModel) raises:
    """Compare with the values the scene was built from."""
    if model.count != N_SAMPLE or model.sh_degree != 1:
        raise Error("wrong number of gaussians or colour coefficients")
    var got: List[List[Float32]] = []
    var expected: List[List[Float32]] = [[], [], [], [], []]
    for g in range(N_SAMPLE):
        var p = sample_point(g)
        var q = p.quat_wxyz()
        for k in range(3):
            expected[0].append(p.mean[k])
            expected[1].append(q[k + 1])
            expected[2].append(p.log_scale[k])
            expected[4].append((p.rgb[k] - 0.5) / SH_C0)
        expected[1].append(q[0])
        expected[3].append(p.logit)
        for coefficient in range(3):
            for k in range(3):
                expected[4].append(sample_rest(p, coefficient, k))
    for param in model.parameters():
        var values: List[Float32] = []
        with param.data.map_to_host() as host:
            for i in range(len(param.data)):
                values.append(host[i])
        got.append(values^)
    for p in range(5):
        if got[p] != expected[p]:
            raise Error(t"parameter {p} is not as written")
    print("  loaded exactly as written")


def check_render(ctx: DeviceContext, model: GaussianModel) raises:
    var cameras = Cameras.look_at(
        ctx, Vec3(0.0, -1.0, -5.0), Vec3(), WIDTH, HEIGHT
    )
    var output = model.render(ctx, cameras)

    var host = HostScene([], [], [], [], [])
    with output.colors.map_to_host() as colors:
        for g in range(N_SAMPLE):
            var p = sample_point(g)
            var q = p.quat_wxyz()
            q /= sqrt((q * q).reduce_add())
            host.quats.extend([q[1], q[2], q[3], q[0]])
            for k in range(3):
                host.means.append(p.mean[k])
                host.scales.append(exp(p.log_scale[k]))
                # Seen from this camera; `sh_test` checks these.
                host.colors.append(colors[g * CDIM + k])
            host.opacities.append(1.0 / (1.0 + exp(-p.logit)))

    var view: List[Float32] = []
    with cameras.viewmats.map_to_host() as values:
        for i in range(16):
            view.append(values[i])
    var ks: List[Float32] = []
    with cameras.ks.map_to_host() as values:
        for i in range(9):
            ks.append(values[i])
    var image = Image(WIDTH, HEIGHT, [], [])
    with output.image.data.map_to_host() as values:
        for i in range(WIDTH * HEIGHT * CDIM):
            image.colors.append(values[i])
    with output.alpha.data.map_to_host() as values:
        for i in range(WIDTH * HEIGHT):
            image.alphas.append(values[i])
    HostImage(host, view, ks, WIDTH, HEIGHT, [0.0, 0.0, 0.0]).check(
        "render vs float64 reference", image, 1e-4
    )

    # In 8 bits, rounded to nearest.
    var rgb = output.to_rgb()
    for i in range(len(rgb.pixels)):
        var value = image.colors[i].clamp(0.0, 1.0) * 255.0
        if not abs(Float32(rgb.pixels[i]) - value) <= 0.5001:
            raise Error(t"8-bit value {i} is {rgb.pixels[i]}, not {value}")


def check_look_at(ctx: DeviceContext) raises:
    """From the right of the target, higher up and turned by hand."""
    var cameras = Cameras.look_at(
        ctx, Vec3(5.0, -1.0, 2.0), Vec3(1.0, 2.0, 2.0), 200, 400, fov=90.0
    )
    # fmt: off
    var expected: List[Float32] = [
        0.0, 0.0, 1.0, -2.0,
        0.6, 0.8, 0.0, -2.2,
        -0.8, 0.6, 0.0, 4.6,
        0.0, 0.0, 0.0, 1.0,
        200.0, 0.0, 100.0,
        0.0, 200.0, 200.0,
        0.0, 0.0, 1.0,
    ]
    # fmt: on
    with cameras.viewmats.map_to_host() as view, cameras.ks.map_to_host() as k:
        for i in range(25):
            var got = view[i] if i < 16 else k[i - 16]
            if not abs(got - expected[i]) <= 1e-4:
                raise Error(t"look_at: value {i} is {got}, not {expected[i]}")
    print("  look_at: the camera is where it should be")


def read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def check_error(
    ctx: DeviceContext, path: String, text: String, expected: String
) raises:
    with open(path, "w") as f:
        f.write(text)
    try:
        _ = load_ply(ctx, path)
    except error:
        if expected in String(error):
            return
        raise Error(t"unexpected message: {error}")
    raise Error(t"no error where one about '{expected}' is due")


def check_files(ctx: DeviceContext, model: GaussianModel) raises:
    with TemporaryDirectory() as folder:
        # The first file has other properties in another order.
        save_ply(folder + "/a.ply", model)
        var again = load_ply(ctx, folder + "/a.ply")
        check_loaded(again)
        save_ply(folder + "/b.ply", again)
        if read(folder + "/a.ply") != read(folder + "/b.ply"):
            raise Error("saving twice gives different files")
        # What the original viewer expects, in this order.
        var header = String(
            "ply\nformat binary_little_endian 1.0\nelement vertex ",
            N_SAMPLE,
            "\n",
        )
        for name in String(
            "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 f_rest_0 f_rest_1 f_rest_2"
            " f_rest_3 f_rest_4 f_rest_5 f_rest_6 f_rest_7 f_rest_8 opacity"
            " scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
        ).split():
            header += String("property float ", name, "\n")
        header += "end_header\n"
        var saved = read(folder + "/a.ply")
        if saved[0 : header.byte_length()] != header.as_bytes():
            raise Error("the saved header is not the usual one")
        if len(saved) != header.byte_length() + N_SAMPLE * 26 * 4:
            raise Error("the saved file has the wrong length")

        # A rotation of zeros means none.
        with again.quats.data.map_to_host() as quats:
            for k in range(4):
                quats[4 + k] = 0.0
        save_ply(folder + "/b.ply", again)
        again = load_ply(ctx, folder + "/b.ply")
        with again.quats.data.map_to_host() as quats:
            if quats[6] != 0.0 or quats[7] != 1.0:
                raise Error("a rotation of zeros was not replaced")

        var path = folder + "/bad.ply"
        var start = String("ply\nformat binary_little_endian 1.0\n")
        var vertex = String("element vertex 1\nproperty float x\n")
        var end = String("end_header\n")
        check_error(ctx, path, "", "not a PLY")
        check_error(ctx, path, "solid\n" + start, "not a PLY")
        check_error(ctx, path, start + vertex, "cut short")
        check_error(
            ctx, path, "ply\nformat ascii 1.0\n" + vertex + end, "binary"
        )
        check_error(
            ctx, path, start + "element face 1\n" + vertex + end, "first"
        )
        check_error(
            ctx,
            path,
            start + "element vertex 1\nproperty uchar red\n" + end,
            "not a float",
        )
        check_error(ctx, path, start + vertex + end + "abc", "too short")
        check_error(
            ctx, path, start + vertex + end + "abcd", "not a gaussian splat"
        )
        # Too few coefficients for degree 1.
        check_error(
            ctx,
            path,
            start + vertex + "property float f_rest_0\n" + end + "abcdefgh",
            "whole SH degree",
        )
    print("  saving and loading changes nothing; bad files are rejected")


def main() raises:
    var ctx = DeviceContext()
    write_sample_ply(SAMPLE_PATH)
    var model = load_ply(ctx, SAMPLE_PATH)
    check_loaded(model)
    check_look_at(ctx)
    check_render(ctx, model)
    check_files(ctx, model)
    print("PASS: PLY files load, render and save correctly")
