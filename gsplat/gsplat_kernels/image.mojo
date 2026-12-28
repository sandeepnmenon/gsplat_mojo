"""Loads photos, JPEG or PNG, as 8-bit RGB, and saves images as PNG."""

from gsplat_kernels.jpeg import decode_jpeg
from gsplat_kernels.png import PNG_SIGNATURE, decode_png, encode_png


@fieldwise_init
struct RgbImage(Copyable, Movable):
    """8-bit RGB pixels, row by row from the top left."""

    var width: Int
    var height: Int
    var pixels: List[UInt8]  # [H, W, 3]


def load_image(path: String) raises -> RgbImage:
    """The file's content tells its format; its name does not matter."""
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()
    try:
        if len(data) >= 2 and data[0] == 0xFF and data[1] == 0xD8:
            return decode_jpeg(data)
        if len(data) >= 8 and data[0:8] == materialize[PNG_SIGNATURE]():
            return decode_png(data)
    except error:
        raise Error(t"{path}: {error}")
    raise Error(t"{path}: not a JPEG or PNG file")


def save_png(path: String, image: RgbImage) raises:
    with open(path, "w") as f:
        f.write_bytes(encode_png(image))
