"""Self-checking test for the JPEG and PNG decoders. Needs no GPU.

Each image in `tests/data` stores its pixels in a different way. It is compared
with the `.rgb` file next to it, the pixels libjpeg-turbo or libpng decodes
from it. Damaged and unsupported files must raise an error.
"""

from gsplat_kernels.image import load_image
from gsplat_kernels.jpeg import decode_jpeg
from gsplat_kernels.png import decode_png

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
    print("PASS: JPEG and PNG pixels are right, and bad files are rejected")
