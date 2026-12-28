"""Self-checking test for the JPEG decoder. Needs no GPU.

Each `tests/data/*.jpg` stores its colour in a different way. It is compared
with the `.rgb` file next to it, the pixels libjpeg-turbo decodes from it.
Damaged and unsupported files must raise an error.
"""

from gsplat_kernels.jpeg import decode_jpeg, load_jpeg

comptime DATA = "tests/data/"
# libjpeg rounds after every step and this decoder only at the end.
comptime MAX_DIFFERENCE = 3
comptime MEAN_DIFFERENCE = 0.6


def read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def check_file(name: String, width: Int, height: Int) raises:
    var image = load_jpeg(DATA + name + ".jpg")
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
    if largest > MAX_DIFFERENCE or mean > MEAN_DIFFERENCE:
        raise Error(t"{name}: the pixels are wrong")


def rejected(data: List[UInt8]) -> Bool:
    try:
        _ = decode_jpeg(data)
        return False
    except:
        return True


def main() raises:
    check_file("full_colour", 17, 33)
    check_file("halved_across", 17, 33)
    check_file("halved_colour", 45, 35)  # with restart markers
    check_file("separate_planes", 17, 33)
    check_file("grey", 45, 35)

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
    print("PASS: pixels match libjpeg-turbo, and bad files are rejected")
