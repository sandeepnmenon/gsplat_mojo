"""Renders a splat to PNG: `pixi run render <splat.ply>`."""

from std.math import sqrt
from std.os import makedirs
from std.os.path import dirname
from std.sys import exit, stderr
from max.gpu.host import DeviceContext

from gsplat_kernels.colmap import load_colmap
from gsplat_kernels.image import save_png
from gsplat_kernels.model import Cameras, GaussianModel
from gsplat_kernels.ply import load_ply
from gsplat_kernels.trainer import evaluate
from gsplat_kernels.vec import Vec3
from options import Options

comptime USAGE = """Render a gaussian splat to PNG images.

usage: pixi run render <splat.ply> [options]

One view, by default of the middle of the splat:
  --output FILE       the image (render.png)
  --eye X,Y,Z         where the camera is
  --target X,Y,Z      what it looks at
  --fov DEGREES       angle of view across the longer side (60)
  --size WxH          pixels (1280x720)

Or the views of the photos it was trained on, and how well they match:
  --scene FOLDER      the scene given to `pixi run train`
  --images FOLDER     folder of photos in the scene (images)
  --downscale N       shrink the photos N times (until they fit 1600 pixels)
  --every N           only every Nth photo; 8 gives the ones held out (1)
  --output FOLDER     where to put the images (renders)
"""


def render_scene(
    ctx: DeviceContext, model: GaussianModel, options: Options
) raises:
    var every = options.count("every", 1)
    if every == 0:
        raise Error("--every must be at least 1")
    var output = options.text("output", "renders")
    var scene = load_colmap(
        options.values["scene"],
        images=options.text("images", "images"),
        downscale=options.count("downscale", 0),
    )
    var views: List[Int] = []
    for i in range(0, len(scene.views), every):
        ref view = scene.views[i]
        var name = view.name[byte = : view.name.rfind(".")]
        var path = String(output, "/", name, ".png")
        makedirs(dirname(path), exist_ok=True)
        save_png(path, model.render(ctx, view.cameras(ctx)).to_rgb())
        views.append(i)
    print(t"saved {len(views)} images in {output}")
    var quality = evaluate(ctx, model, scene, views)
    print(t"compared with the photos: PSNR {quality.psnr} dB,", end="")
    print(t" SSIM {quality.ssim}")


def middle(var values: List[Float32]) -> Float32:
    sort(values)
    return values[len(values) // 2]


def render_view(
    ctx: DeviceContext, model: GaussianModel, options: Options
) raises:
    # Medians, because most splats have a few gaussians very far away.
    var centre = Vec3()
    var radius: Float32
    with model.means.data.map_to_host() as means:
        for axis in range(3):
            centre[axis] = middle(
                [means[g * 3 + axis] for g in range(model.count)]
            )
        var distances = List[Float32](capacity=model.count)
        for g in range(model.count):
            var mean = Vec3(means[g * 3], means[g * 3 + 1], means[g * 3 + 2])
            distances.append((mean - centre).length())
        radius = middle(distances^)

    var target = vector(options, "target", centre)
    var eye = vector(options, "eye", target + radius * Vec3(0.0, -1.0, -2.5))
    var size = options.numbers("size", "x", [1280.0, 720.0])
    var fov = options.numbers("fov", ",", [60.0])
    if not (size[0] >= 1.0 and size[1] >= 1.0 and 0.0 < fov[0] < 180.0):
        raise Error("--size or --fov is out of range")
    var output = options.text("output", "render.png")
    if dirname(output) != "":
        makedirs(dirname(output), exist_ok=True)
    var cameras = Cameras.look_at(
        ctx, eye, target, Int(size[0]), Int(size[1]), Float32(fov[0])
    )
    save_png(output, model.render(ctx, cameras).to_rgb())
    print(t"saved {output}, seen from {eye} towards {target}")


def vector(options: Options, name: String, default: Vec3) raises -> Vec3:
    var v = options.numbers(
        name,
        ",",
        [Float64(default.x()), Float64(default.y()), Float64(default.z())],
    )
    return Vec3(Float32(v[0]), Float32(v[1]), Float32(v[2]))


def run() raises:
    var options = Options(
        USAGE,
        [
            "output",
            "eye",
            "target",
            "fov",
            "size",
            "scene",
            "images",
            "downscale",
            "every",
        ],
    )
    var ctx = DeviceContext()
    var model = load_ply(ctx, options.input)
    print(t"{model.count} gaussians, colour of degree {model.sh_degree}")
    if "scene" in options.values:
        render_scene(ctx, model, options)
    else:
        render_view(ctx, model, options)


def main():
    try:
        run()
    except error:
        print("error:", error, file=stderr)
        exit(1)
