"""Decoder and encoder for PNG.

A PNG file stores exact pixels. Each row is first turned into differences from
its neighbours ("filtered"), then everything is compressed with DEFLATE, the
method zip files use. `decode_png` undoes both. It handles every colour type,
bit depth and interlacing. `encode_png` keeps it simple and writes RGB without
filtering or compressing it.

Formats: https://www.w3.org/TR/png-3/ and RFC 1950 and 1951 for DEFLATE.
"""

from std.math import ceildiv

from gsplat_kernels.image import RgbImage

comptime PNG_SIGNATURE: List[UInt8] = [137, 80, 78, 71, 13, 10, 26, 10]

# Colour types.
comptime GREY = 0
comptime RGB = 2
comptime PALETTE = 3
comptime GREY_ALPHA = 4
comptime RGBA = 6

# DEFLATE: lengths and distances are a base plus the value of some extra bits.
# fmt: off
comptime LENGTH_BASE: List[Int] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]
comptime LENGTH_EXTRA: List[Int] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]
comptime DISTANCE_BASE: List[Int] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
    769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]
comptime DISTANCE_EXTRA: List[Int] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8,
    8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]
# The order in which a block stores the lengths of its length codes.
comptime CODE_ORDER: List[Int] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
]
# fmt: on


def decode_png(data: Span[mut=False, UInt8, _]) raises -> RgbImage:
    """Transparent pixels are blended over black, the renderer's background."""
    var width = 0
    var height = 0
    var depth = 0  # bits per sample
    var color_type = 0
    var interlaced = False
    var palette: List[UInt8] = []
    var compressed: List[UInt8] = []

    # The file is a list of chunks: length, type, content and a checksum.
    var at = 8
    while True:
        if at + 12 > len(data):
            raise Error("png: file ends early")
        var length = _u32(data, at)
        if length > len(data) - at - 12:
            raise Error("png: file ends early")
        var kind = data[at + 4 : at + 8]
        var s = data[at + 8 : at + 8 + length]
        at += 12 + length
        if kind == "IHDR".as_bytes():
            if length != 13:
                raise Error("png: invalid header")
            width = _u32(s, 0)
            height = _u32(s, 4)
            depth = Int(s[8])
            color_type = Int(s[9])
            interlaced = s[12] != 0
        elif kind == "PLTE".as_bytes():
            palette = List[UInt8](s)
        elif kind == "IDAT".as_bytes():
            compressed.extend(s)
        elif kind == "IEND".as_bytes():
            break

    var channels: Int
    if color_type == GREY or color_type == PALETTE:
        channels = 1
    elif color_type == GREY_ALPHA:
        channels = 2
    elif color_type == RGB:
        channels = 3
    elif color_type == RGBA:
        channels = 4
    else:
        raise Error("png: invalid colour type")
    if depth not in [1, 2, 4, 8, 16] or (depth < 8 and channels > 1):
        raise Error("png: invalid bit depth")
    # DEFLATE shrinks data at most 1032 times, so a damaged size cannot ask
    # for more memory than the file justifies.
    var bits = channels * depth
    if (
        width == 0
        or height == 0
        or height * ceildiv(width * bits, 8) > 1032 * len(compressed)
    ):
        raise Error("png: invalid image size")

    # An interlaced file holds seven smaller images: every 8th pixel first,
    # then the ones between. Each is (first x, first y, step x, step y).
    var passes: List[Tuple[Int, Int, Int, Int]] = [(0, 0, 1, 1)]
    if interlaced:
        passes = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]

    var rows = _decompress(compressed)
    var image = RgbImage(
        width, height, List[UInt8](length=width * height * 3, fill=0)
    )
    var start = 0
    for x0, y0, x_step, y_step in passes:
        var pass_width = max(ceildiv(width - x0, x_step), 0)
        var pass_height = max(ceildiv(height - y0, y_step), 0)
        if pass_width == 0 or pass_height == 0:
            continue
        var stride = ceildiv(pass_width * bits, 8)
        if start + pass_height * (stride + 1) > len(rows):
            raise Error("png: too few pixels")
        _undo_filters(rows, start, pass_height, stride, ceildiv(bits, 8))
        for y in range(pass_height):
            var row = start + y * (stride + 1) + 1
            for x in range(pass_width):
                var rgb = _read_pixel(
                    rows, row, x, depth, color_type, channels, palette
                )
                var i = (y0 + y * y_step) * width + x0 + x * x_step
                for k in range(3):
                    image.pixels[i * 3 + k] = rgb[k]
        start += pass_height * (stride + 1)
    return image^


def encode_png(image: RgbImage) raises -> List[UInt8]:
    var row_bytes = image.width * 3
    if len(image.pixels) != image.height * row_bytes or row_bytes == 0:
        raise Error("encode_png: the number of pixels does not match the size")
    var rows = List[UInt8](capacity=image.height * (row_bytes + 1))
    for y in range(image.height):
        rows.append(0)  # this row is not filtered
        rows.extend(image.pixels[y * row_bytes : (y + 1) * row_bytes])

    var header: List[UInt8] = []
    _append_u32(header, image.width)
    _append_u32(header, image.height)
    header.extend([UInt8(8), RGB, 0, 0, 0])  # bits per channel, colour type

    # A zlib stream of DEFLATE blocks stored as they are, 65535 bytes at most.
    var stream: List[UInt8] = [0x78, 0x01]
    for start in range(0, len(rows), 65535):
        var size = min(len(rows) - start, 65535)
        stream.append(UInt8(start + size == len(rows)))  # the last block?
        for value in [size, 65535 - size]:
            stream.append(UInt8(value & 255))
            stream.append(UInt8(value >> 8))
        stream.extend(rows[start : start + size])
    # Its checksum, Adler-32.
    var a = 1
    var b = 0
    for byte in rows:
        a = (a + Int(byte)) % 65521
        b = (b + a) % 65521
    _append_u32(stream, b << 16 | a)

    var data = materialize[PNG_SIGNATURE]()
    _append_chunk(data, "IHDR", header)
    _append_chunk(data, "IDAT", stream)
    _append_chunk(data, "IEND", [])
    return data^


def _append_chunk(mut data: List[UInt8], type: String, content: List[UInt8]):
    _append_u32(data, len(content))
    var start = len(data)
    data.extend(type.as_bytes())
    data.extend(content.copy())
    # Checksum of the type and the content, CRC-32.
    var table: List[UInt32] = []
    for i in range(256):
        var value = UInt32(i)
        for _ in range(8):
            value = (value >> 1) ^ (value & 1) * 0xEDB88320
        table.append(value)
    var crc: UInt32 = 0xFFFFFFFF
    for i in range(start, len(data)):
        crc = (crc >> 8) ^ table[Int(crc & 255) ^ Int(data[i])]
    _append_u32(data, Int(~crc))


def _append_u32(mut data: List[UInt8], value: Int):
    for shift in [24, 16, 8, 0]:
        data.append(UInt8(value >> shift & 255))


def _u32(data: Span[mut=False, UInt8, _], at: Int) -> Int:
    var value = 0
    for i in range(4):
        value = (value << 8) | Int(data[at + i])
    return value


def _undo_filters(
    mut rows: List[UInt8], start: Int, height: Int, stride: Int, step: Int
) raises:
    """Turn differences back into values, in place.

    Each row begins with a byte that says what was subtracted from the rest:
    the pixel to the left, the one above, or a mix. `step` is the distance to
    the pixel on the left, in bytes.
    """
    for y in range(height):
        var row = start + y * (stride + 1) + 1
        var kind = rows[row - 1]
        if kind > 4:
            raise Error("png: invalid filter")
        for i in range(row, row + stride):
            var has_left = i - row >= step
            var left = Int(rows[i - step]) if has_left else 0
            var up = Int(rows[i - stride - 1]) if y > 0 else 0
            var guess = 0
            if kind == 1:
                guess = left
            elif kind == 2:
                guess = up
            elif kind == 3:
                guess = (left + up) // 2
            elif kind == 4:  # Paeth: whichever is closest to left + up - corner
                var corner = 0
                if has_left and y > 0:
                    corner = Int(rows[i - stride - 1 - step])
                var to_left = abs(up - corner)
                var to_up = abs(left - corner)
                var to_corner = abs(left + up - 2 * corner)
                if to_left <= to_up and to_left <= to_corner:
                    guess = left
                elif to_up <= to_corner:
                    guess = up
                else:
                    guess = corner
            rows[i] += UInt8(guess)


@always_inline
def _read_pixel(
    rows: List[UInt8],
    row: Int,
    x: Int,
    depth: Int,
    color_type: Int,
    channels: Int,
    palette: List[UInt8],
) raises -> SIMD[DType.uint8, 4]:
    """Pixel `x` of the row that starts at byte `row`, as RGB."""
    var samples = SIMD[DType.uint8, 4](0)
    if depth >= 8:
        var size = depth // 8  # of 16 bits, the first 8 are enough
        for k in range(channels):
            samples[k] = rows[row + (x * channels + k) * size]
    else:
        var shift = 8 - depth - x * depth % 8
        var value = (Int(rows[row + x * depth // 8]) >> shift) & (
            (1 << depth) - 1
        )
        if color_type == GREY:
            value = value * 255 // ((1 << depth) - 1)
        samples[0] = UInt8(value)

    if color_type == PALETTE:
        var entry = Int(samples[0]) * 3
        if entry + 3 > len(palette):
            raise Error("png: a colour is not in the palette")
        return [palette[entry], palette[entry + 1], palette[entry + 2], 0]
    if color_type == GREY or color_type == GREY_ALPHA:
        samples = [samples[0], samples[0], samples[0], samples[1]]
    if color_type == GREY_ALPHA or color_type == RGBA:
        var alpha = Int(samples[3])
        for k in range(3):
            samples[k] = UInt8((Int(samples[k]) * alpha + 127) // 255)
    return samples


# ---------------------------------------------------------------------------
# DEFLATE decompression.
# ---------------------------------------------------------------------------
struct Codes(Movable):
    """A Huffman code, looked up with the next 15 bits of the file."""

    var symbols: List[UInt16]
    var lengths: List[UInt8]  # 0 where no code matches

    def __init__(out self, code_lengths: Span[mut=False, UInt8, _]) raises:
        """Codes are numbered in order of length, then of symbol."""
        self.symbols = List[UInt16](length=1 << 15, fill=0)
        self.lengths = List[UInt8](length=1 << 15, fill=0)
        var code = 0
        for length in range(1, 16):
            for symbol in range(len(code_lengths)):
                if Int(code_lengths[symbol]) != length:
                    continue
                if code >= 1 << length:
                    raise Error("png: invalid Huffman code")
                # The file stores a code's first bit lowest: reverse it, then
                # fill in everything that can follow.
                var reversed = 0
                for bit in range(length):
                    reversed |= ((code >> bit) & 1) << (length - 1 - bit)
                for i in range(reversed, 1 << 15, 1 << length):
                    self.symbols[i] = UInt16(symbol)
                    self.lengths[i] = UInt8(length)
                code += 1
            code <<= 1


struct BitReader[origin: ImmOrigin]:
    """Reads the compressed data least significant bit first."""

    var data: Span[UInt8, Self.origin]
    var position: Int
    var buffer: UInt64
    var available: Int  # bits in the buffer

    def __init__(out self, data: Span[UInt8, Self.origin], position: Int):
        self.data = data
        self.position = position
        self.buffer = 0
        self.available = 0

    def peek(mut self, n: Int) -> Int:
        """The next `n` bits, at most 16; zeros after the end of the data."""
        while self.available < n and self.position < len(self.data):
            self.buffer |= UInt64(self.data[self.position]) << UInt64(
                self.available
            )
            self.position += 1
            self.available += 8
        return Int(self.buffer) & ((1 << n) - 1)

    def skip(mut self, n: Int) raises:
        if n > self.available:
            raise Error("png: file ends early")
        self.buffer >>= UInt64(n)
        self.available -= n

    def bits(mut self, n: Int) raises -> Int:
        var value = self.peek(n)
        self.skip(n)
        return value

    def symbol(mut self, codes: Codes) raises -> Int:
        var i = self.peek(15)
        var length = Int(codes.lengths[i])
        if length == 0:
            raise Error("png: invalid Huffman code")
        self.skip(length)
        return Int(codes.symbols[i])


def _decompress(data: List[UInt8]) raises -> List[UInt8]:
    """The original bytes of a zlib stream."""
    if len(data) < 6 or data[0] & 15 != 8:
        raise Error("png: invalid compressed data")
    var output: List[UInt8] = []
    var reader = BitReader(Span(data), 2)
    var is_last = False
    while not is_last:
        is_last = reader.bits(1) == 1
        var kind = reader.bits(2)
        if kind == 0:  # stored as is, from the next whole byte
            reader.skip(reader.available % 8)
            var length = reader.bits(16)
            if reader.bits(16) != length ^ 0xFFFF:
                raise Error("png: invalid stored block")
            for _ in range(length):
                output.append(UInt8(reader.bits(8)))
        elif kind == 1:  # a code fixed by the standard
            var lengths = List[UInt8](length=144, fill=8)
            lengths.resize(256, 9)
            lengths.resize(280, 7)
            lengths.resize(288, 8)
            _decompress_block(
                reader,
                Codes(lengths),
                Codes(List[UInt8](length=30, fill=5)),
                output,
            )
        elif kind == 2:  # a code of its own, stored first
            var n_literals = reader.bits(5) + 257
            var n_distances = reader.bits(5) + 1
            var lengths = _read_code_lengths(reader, n_literals + n_distances)
            _decompress_block(
                reader,
                Codes(lengths[0:n_literals]),
                Codes(lengths[n_literals:]),
                output,
            )
        else:
            raise Error("png: invalid block")

    # Adler-32 checksum, highest byte first.
    reader.skip(reader.available % 8)
    var expected = 0
    for _ in range(4):
        expected = (expected << 8) | reader.bits(8)
    var a = 1
    var b = 0
    for byte in output:
        a = (a + Int(byte)) % 65521
        b = (b + a) % 65521
    if (b << 16) | a != expected:
        raise Error("png: the pixels are damaged")
    return output^


def _read_code_lengths(mut reader: BitReader, n: Int) raises -> List[UInt8]:
    """The code lengths are compressed too, with a code of their own."""
    var n_codes = reader.bits(4) + 4
    var code_lengths = List[UInt8](length=19, fill=0)
    for i in range(n_codes):
        code_lengths[materialize[CODE_ORDER]()[i]] = UInt8(reader.bits(3))
    var codes = Codes(code_lengths)
    var lengths: List[UInt8] = []
    while len(lengths) < n:
        var symbol = reader.symbol(codes)
        var value = UInt8(symbol)
        var repeat = 1
        if symbol == 16:
            if len(lengths) == 0:
                raise Error("png: invalid code lengths")
            value = lengths[len(lengths) - 1]
            repeat = 3 + reader.bits(2)
        elif symbol == 17:
            value = 0
            repeat = 3 + reader.bits(3)
        elif symbol == 18:
            value = 0
            repeat = 11 + reader.bits(7)
        for _ in range(repeat):
            lengths.append(value)
    if len(lengths) != n:
        raise Error("png: invalid code lengths")
    return lengths^


def _decompress_block(
    mut reader: BitReader,
    literals: Codes,
    distances: Codes,
    mut output: List[UInt8],
) raises:
    """A symbol is a byte, the end of the block, or "copy `length` bytes from
    `distance` bytes back"."""
    var length_base = materialize[LENGTH_BASE]()
    var length_extra = materialize[LENGTH_EXTRA]()
    var distance_base = materialize[DISTANCE_BASE]()
    var distance_extra = materialize[DISTANCE_EXTRA]()
    while True:
        var symbol = reader.symbol(literals)
        if symbol < 256:
            output.append(UInt8(symbol))
            continue
        if symbol == 256:
            return
        symbol -= 257
        if symbol >= len(length_base):
            raise Error("png: invalid length")
        var length = length_base[symbol] + reader.bits(length_extra[symbol])
        symbol = reader.symbol(distances)
        if symbol >= len(distance_base):
            raise Error("png: invalid distance")
        var distance = distance_base[symbol] + reader.bits(
            distance_extra[symbol]
        )
        if distance > len(output):
            raise Error("png: invalid distance")
        # One at a time: the copy may overlap itself, which repeats a pattern.
        for _ in range(length):
            output.append(output[len(output) - distance])
