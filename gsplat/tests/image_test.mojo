"""Self-checking test for the JPEG and PNG decoders. Needs no GPU.

Each image in `tests/data` stores its pixels in a different way. It is compared
with the `.rgb` file next to it, the pixels libjpeg-turbo or libpng decodes
from it. Damaged and unsupported files must raise an error. Saved PNGs must load
as the same pixels, and one is compared with the bytes zlib makes.
"""

from gsplat_kernels.image import RgbImage, load_image
from gsplat_kernels.jpeg import decode_jpeg
from gsplat_kernels.png import decode_png, encode_png

comptime DATA = "tests/data/"
# libjpeg rounds after every step and this decoder only at the end.
comptime MAX_DIFFERENCE = 3
comptime MEAN_DIFFERENCE = 0.6


def read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def check_file(name: String, format: String, width: Int, height: Int) raises:
    var image = load_image(DATA + name + format)
    var expected = read(DATA + name + ".rgb")
    if image.width != width or image.height != height:
        raise Error(t"{name}: decoded as {image.width} x {image.height}")
    if len(image.pixels) != len(expected):
        raise Error(t"{name}: {len(image.pixels)} values")
    var largest = 0
    var total = 0
    for i in range(len(expected)):
        var difference = abs(Int(image.pixels[i]) - Int(expected[i]))
        largest = max(largest, difference)
        total += difference
    var mean = Float64(total) / Float64(len(expected))
    print(t"{name}: differs by {mean} of 255 on average, {largest} at most")
    if format == ".png" and largest > 0:
        raise Error(t"{name}: PNG pixels must be exact")
    if largest > MAX_DIFFERENCE or mean > MEAN_DIFFERENCE:
        raise Error(t"{name}: the pixels are wrong")


def rejected(data: List[UInt8]) -> Bool:
    try:
        if len(data) > 0 and data[0] == 137:
            _ = decode_png(data)
        else:
            _ = decode_jpeg(data)
        return False
    except:
        return True


def check_encoder() raises:
    # fmt: off
    var expected: List[UInt8] = [
        137, 80, 78, 71, 13, 10, 26, 10,
        0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 1, 8, 2, 0, 0, 0,
        123, 64, 232, 221,
        0, 0, 0, 18, 73, 68, 65, 84, 120, 1, 1, 7, 0, 248, 255,
        0, 1, 2, 3, 250, 251, 252, 6, 3, 2, 248, 12, 130, 192, 73,
        0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ]
    # fmt: on
    if encode_png(RgbImage(2, 1, [1, 2, 3, 250, 251, 252])) != expected:
        raise Error("the file for a 2 x 1 image is wrong")

    # One block of 65535 bytes exactly, and several of them.
    for width, height in [(1, 1), (4681, 5), (71, 1000), (7281, 3)]:
        var pixels: List[UInt8] = []
        for i in range(width * height * 3):
            pixels.append(UInt8((i * i // 7 + i) % 256))
        var image = decode_png(encode_png(RgbImage(width, height, pixels^)))
        if image.width != width or image.height != height:
            raise Error(t"saved {width} x {height}, loaded another size")
        for i in range(width * height * 3):
            if Int(image.pixels[i]) != (i * i // 7 + i) % 256:
                raise Error(t"{width} x {height}: value {i} changed")
    print("saved PNGs load as the same pixels")


def main() raises:
    check_file("full_colour", ".jpg", 17, 33)
    check_file("halved_across", ".jpg", 17, 33)
    check_file("halved_colour", ".jpg", 45, 35)  # with restart markers
    check_file("separate_planes", ".jpg", 17, 33)
    check_file("grey", ".jpg", 45, 35)
    check_file("colour", ".png", 17, 33)
    check_file("transparent", ".png", 17, 33)
    check_file("interlaced_palette", ".png", 17, 33)
    check_file("grey_16_bit", ".png", 17, 33)

    if not rejected(read(DATA + "progressive.jpg")):
        raise Error("a progressive file was not rejected")
    var whole = read(DATA + "halved_colour.jpg")
    for size in range(len(whole) - 2):  # the last two bytes only mark the end
        if not rejected(List[UInt8](whole[0:size])):
            raise Error(t"a file cut off after {size} bytes was not rejected")
    var short = read(DATA + "full_colour.jpg")  # no restart markers to miss
    short.shrink(len(short) - 100)
    short.extend([UInt8(0xFF), 0xD9])  # the end marker, too early
    if not rejected(short):
        raise Error("a file without its last blocks was not rejected")

    var png = read(DATA + "colour.png")
    for size in range(len(png)):
        if not rejected(List[UInt8](png[0:size])):
            raise Error(t"a PNG cut off after {size} bytes was not rejected")
    png[len(png) - 40] ^= 1  # in the compressed pixels
    if not rejected(png):
        raise Error("a damaged PNG was not rejected")
    check_encoder()
    print("PASS: JPEG and PNG pixels are right, and bad files are rejected")
