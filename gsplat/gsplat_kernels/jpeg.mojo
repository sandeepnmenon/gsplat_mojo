"""Decoder for baseline JPEG, the format photo datasets and COLMAP use.

A JPEG file stores each colour plane as 8 x 8 blocks of cosine coefficients,
compressed with Huffman codes. `load_jpeg` reads the header segments, decodes
the blocks into planes, then scales the colour planes up to full size and
converts them to RGB. Section numbers refer to the standard, ITU T.81.

Progressive files, CMYK and more than 8 bits per sample are rejected.
"""

from std.math import ceildiv, cos, floor, pi, sqrt

comptime Block = Array[Float32, 64]
comptime Row = SIMD[DType.float32, 8]

# Where the i-th stored coefficient belongs in its 8 x 8 block.
# fmt: off
comptime ZIGZAG: List[Int] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]
# fmt: on


@fieldwise_init
struct RgbImage(Copyable, Movable):
    """8-bit RGB pixels, row by row from the top left."""

    var width: Int
    var height: Int
    var pixels: List[UInt8]  # [H, W, 3]


struct Huffman(Copyable, Movable):
    """A Huffman table, looked up with the next 16 bits of the file."""

    var symbols: List[UInt8]
    var lengths: List[UInt8]  # 0 where no code matches

    def __init__(out self):
        self.symbols = []
        self.lengths = []

    def __init__(
        out self,
        counts: Span[mut=False, UInt8, _],
        symbols: Span[mut=False, UInt8, _],
    ) raises:
        """`counts[i]` codes have i + 1 bits; codes are consecutive (C.2)."""
        self.symbols = List[UInt8](length=1 << 16, fill=0)
        self.lengths = List[UInt8](length=1 << 16, fill=0)
        var start = 0
        var next = 0
        for i in range(16):
            for _ in range(Int(counts[i])):
                var end = start + (1 << (15 - i))
                if end > 1 << 16:
                    raise Error("jpeg: invalid Huffman table")
                for prefix in range(start, end):
                    self.symbols[prefix] = symbols[next]
                    self.lengths[prefix] = UInt8(i + 1)
                start = end
                next += 1


struct BitReader[origin: ImmOrigin]:
    """Reads the compressed data most significant bit first."""

    var data: Span[UInt8, Self.origin]
    var position: Int
    var buffer: UInt64
    var available: Int  # bits in the buffer
    var padding: Int  # how many of them, at the end, are not from the file

    def __init__(out self, data: Span[UInt8, Self.origin], position: Int):
        self.data = data
        self.position = position
        self.buffer = 0
        self.available = 0
        self.padding = 0

    def peek16(mut self) -> Int:
        while self.available < 16:
            var i = self.position
            var byte: UInt8 = 0
            if i < len(self.data) and self.data[i] != 0xFF:
                byte = self.data[i]
                self.position += 1
            elif i + 1 < len(self.data) and self.data[i + 1] == 0:
                byte = 0xFF  # stored as FF 00
                self.position += 2
            else:
                self.padding += 8  # stay in front of the marker
            self.buffer = (self.buffer << 8) | UInt64(byte)
            self.available += 8
        return Int((self.buffer >> UInt64(self.available - 16)) & 0xFFFF)

    def skip(mut self, n: Int) raises:
        self.available -= n
        if self.available < self.padding:
            raise Error("jpeg: file ends early")

    def symbol(mut self, table: Huffman) raises -> Int:
        var prefix = self.peek16()
        var length = Int(table.lengths[prefix])
        if length == 0:
            raise Error("jpeg: invalid Huffman code")
        self.skip(length)
        return Int(table.symbols[prefix])

    def signed(mut self, n: Int) raises -> Int:
        """An n-bit number whose first bit tells its sign (F.2.2.1)."""
        if n == 0:
            return 0
        var value = self.peek16() >> (16 - n)
        self.skip(n)
        if value < 1 << (n - 1):
            value -= (1 << n) - 1
        return value

    def restart(mut self) raises:
        """Continue after the next restart marker, FF D0 to FF D7."""
        self.buffer = 0
        self.available = 0
        self.padding = 0
        if (
            self.position + 1 >= len(self.data)
            or self.data[self.position] != 0xFF
            or not 0xD0 <= self.data[self.position + 1] <= 0xD7
        ):
            raise Error("jpeg: missing restart marker")
        self.position += 2


struct Component(Copyable, Movable):
    """One colour plane, possibly stored at reduced size."""

    var id: UInt8
    var h: Int  # blocks per coding unit, across and down
    var v: Int
    var quantization: Int  # table numbers
    var dc_table: Int
    var ac_table: Int
    var width: Int
    var height: Int
    var stride: Int  # of `plane`, which holds whole coding units
    var plane: List[Float32]

    def __init__(out self, id: UInt8, h: Int, v: Int, quantization: Int):
        self.id = id
        self.h = h
        self.v = v
        self.quantization = quantization
        self.dc_table = 0
        self.ac_table = 0
        self.width = 0
        self.height = 0
        self.stride = 0
        self.plane = []


def load_jpeg(path: String) raises -> RgbImage:
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()
    try:
        return decode_jpeg(data)
    except error:
        raise Error(t"{path}: {error}")


def decode_jpeg(data: Span[mut=False, UInt8, _]) raises -> RgbImage:
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        raise Error("not a JPEG file")
    var width = 0
    var height = 0
    var components: List[Component] = []
    var quantization = List[Block](length=4, fill=Block(fill=0.0))
    var dc_tables = List[Huffman](length=4, fill=Huffman())
    var ac_tables = List[Huffman](length=4, fill=Huffman())
    var restart_interval = 0
    var is_rgb = False

    # The file is a list of segments: FF, a marker, a length, and the content.
    var at = 2
    while True:
        while at + 1 < len(data) and data[at] == 0xFF and data[at + 1] == 0xFF:
            at += 1  # padding
        if at + 1 >= len(data) or data[at] != 0xFF:
            raise Error("jpeg: damaged or incomplete file")
        var marker = data[at + 1]
        if marker == 0xD9:  # EOI: end of image
            break
        if at + 4 > len(data):
            raise Error("jpeg: file ends early")
        var end = at + 2 + _u16(data, at + 2)
        if end > len(data) or end < at + 4:
            raise Error("jpeg: file ends early")
        var s = data[at + 4 : end]
        at = end

        if marker == 0xDB:  # DQT: quantization tables
            var i = 0
            while i < len(s):
                var wide = s[i] >> 4 != 0  # 16-bit entries
                _need(s, i + 1 + (128 if wide else 64))
                ref table = quantization[Int(s[i] & 3)]
                i += 1
                for k in range(64):
                    var entry = _u16(s, i) if wide else Int(s[i])
                    table[materialize[ZIGZAG]()[k]] = Float32(entry)
                    i += 2 if wide else 1
        elif marker == 0xC4:  # DHT: Huffman tables
            var i = 0
            while i < len(s):
                _need(s, i + 17)
                var n_symbols = 0
                for k in range(16):
                    n_symbols += Int(s[i + 1 + k])
                _need(s, i + 17 + n_symbols)
                var table = Huffman(
                    s[i + 1 : i + 17], s[i + 17 : i + 17 + n_symbols]
                )
                if s[i] >> 4 == 0:
                    dc_tables[Int(s[i] & 3)] = table^
                else:
                    ac_tables[Int(s[i] & 3)] = table^
                i += 17 + n_symbols
        elif marker == 0xDD:  # DRI: restart interval
            _need(s, 2)
            restart_interval = _u16(s, 0)
        elif marker == 0xEE:  # APP14: Adobe's note on the colour space
            is_rgb = len(s) >= 12 and s[0] == 0x41 and s[11] == 0
        elif marker == 0xC0 or marker == 0xC1:  # SOF: image size and planes
            _need(s, 6)
            if s[0] != 8:
                raise Error("jpeg: only 8 bits per sample are supported")
            height = _u16(s, 1)
            width = _u16(s, 3)
            if width == 0 or height == 0:
                raise Error("jpeg: the image is empty")
            # Every 8 x 8 block takes at least two bits, so a damaged size
            # cannot ask for more memory than the file justifies.
            if ceildiv(width, 8) * ceildiv(height, 8) > 4 * len(data):
                raise Error("jpeg: file ends early")
            components = _read_components(s, width, height)
        elif 0xC2 <= marker <= 0xCF and marker != 0xC8 and marker != 0xCC:
            raise Error(
                "jpeg: only baseline files are supported, and this one is"
                " progressive or arithmetic coded"
            )
        elif marker == 0xDA:  # SOS: the compressed blocks follow
            at = _decode_scan(
                data,
                at,
                s,
                components,
                width,
                height,
                quantization,
                dc_tables,
                ac_tables,
                restart_interval,
            )
    if len(components) == 0:
        raise Error("jpeg: the file holds no image")
    return _to_rgb(components, width, height, is_rgb)


def _need(s: Span[mut=False, UInt8, _], n: Int) raises:
    if len(s) < n:
        raise Error("jpeg: a header segment is too short")


def _u16(data: Span[mut=False, UInt8, _], at: Int) -> Int:
    return (Int(data[at]) << 8) | Int(data[at + 1])


def _read_components(
    s: Span[mut=False, UInt8, _], width: Int, height: Int
) raises -> List[Component]:
    var n = Int(s[5])
    if n != 1 and n != 3:
        raise Error(t"jpeg: {n} colour planes; only grey and RGB are supported")
    _need(s, 6 + 3 * n)
    var components: List[Component] = []
    var h_max = 1
    var v_max = 1
    for i in range(n):
        var h = Int(s[7 + 3 * i] >> 4)
        var v = Int(s[7 + 3 * i] & 15)
        if not (1 <= h <= 4 and 1 <= v <= 4):
            raise Error("jpeg: invalid sampling factor")
        components.append(Component(s[6 + 3 * i], h, v, Int(s[8 + 3 * i] & 3)))
        h_max = max(h_max, h)
        v_max = max(v_max, v)
    for ref c in components:
        c.width = ceildiv(width * c.h, h_max)
        c.height = ceildiv(height * c.v, v_max)
        c.stride = ceildiv(width, 8 * h_max) * c.h * 8
        var rows = ceildiv(height, 8 * v_max) * c.v * 8
        c.plane = List[Float32](length=c.stride * rows, fill=0.0)
    return components^


def _decode_scan(
    data: Span[mut=False, UInt8, _],
    start: Int,
    s: Span[mut=False, UInt8, _],
    mut components: List[Component],
    width: Int,
    height: Int,
    quantization: List[Block],
    dc_tables: List[Huffman],
    ac_tables: List[Huffman],
    restart_interval: Int,
) raises -> Int:
    """Decode the planes that header `s` lists; return where the data ends."""
    _need(s, 1)
    _need(s, 1 + 2 * Int(s[0]))
    var in_scan: List[Int] = []
    for i in range(Int(s[0])):
        for c in range(len(components)):
            if components[c].id == s[1 + 2 * i]:
                components[c].dc_table = Int(s[2 + 2 * i] >> 4) & 3
                components[c].ac_table = Int(s[2 + 2 * i] & 3)
                in_scan.append(c)
    if len(in_scan) == 0 or len(in_scan) != Int(s[0]):
        raise Error("jpeg: invalid scan header")
    for c in in_scan:
        if (
            len(dc_tables[components[c].dc_table].lengths) == 0
            or len(ac_tables[components[c].ac_table].lengths) == 0
        ):
            raise Error("jpeg: a Huffman table is missing")

    # A coding unit holds h x v blocks of every plane, but a plane on its own
    # is stored block by block (A.2).
    var alone = len(in_scan) == 1
    ref first = components[in_scan[0]]
    var h_max = 1
    var v_max = 1
    for c in components:
        h_max = max(h_max, c.h)
        v_max = max(v_max, c.v)
    var units_x = ceildiv(first.width, 8) if alone else ceildiv(
        width, 8 * h_max
    )
    var units_y = ceildiv(first.height, 8) if alone else ceildiv(
        height, 8 * v_max
    )

    var basis = _cosines()
    var reader = BitReader(data, start)
    var last_dc = List[Int](length=len(components), fill=0)
    for unit in range(units_x * units_y):
        if restart_interval > 0 and unit > 0 and unit % restart_interval == 0:
            reader.restart()
            for ref dc in last_dc:
                dc = 0
        for c in in_scan:
            ref component = components[c]
            var h = 1 if alone else component.h
            var v = 1 if alone else component.v
            for b in range(h * v):
                var block = _decode_block(
                    reader,
                    dc_tables[component.dc_table],
                    ac_tables[component.ac_table],
                    quantization[component.quantization],
                    last_dc[c],
                )
                var x = (unit % units_x * h + b % h) * 8
                var y = (unit // units_x * v + b // h) * 8
                _inverse_dct(
                    block,
                    basis,
                    component.plane,
                    y * component.stride + x,
                    component.stride,
                )
    # The reader stops in front of the next marker, unless there is filler.
    var end = reader.position
    while end + 1 < len(data) and (data[end] != 0xFF or data[end + 1] == 0):
        end += 1
    return end


def _decode_block(
    mut reader: BitReader,
    dc_table: Huffman,
    ac_table: Huffman,
    quantization: Block,
    mut last_dc: Int,
) raises -> Block:
    """Cosine coefficients of one block, scaled back up (F.2.2)."""
    var block = Block(fill=0.0)
    last_dc += reader.signed(reader.symbol(dc_table) & 15)
    block[0] = Float32(last_dc) * quantization[0]
    var k = 1
    while k < 64:
        var symbol = reader.symbol(ac_table)
        var size = symbol & 15
        if size == 0 and symbol != 0xF0:
            break  # the rest is zero
        k += symbol >> 4  # that many zeros first
        if k > 63:
            raise Error("jpeg: too many coefficients in a block")
        var i = materialize[ZIGZAG]()[k]
        block[i] = Float32(reader.signed(size)) * quantization[i]
        k += 1
    return block^


def _cosines() -> Array[Row, 8]:
    """Row `u` is the u-th cosine of the transform (A.3.3) at 8 pixels."""
    var rows = Array[Row, 8](fill=0.0)
    for u in range(8):
        for x in range(8):
            var scale = sqrt(0.125) if u == 0 else 0.5
            rows[u][x] = Float32(
                scale * cos(Float64((2 * x + 1) * u) * pi / 16.0)
            )
    return rows^


def _inverse_dct(
    block: Block,
    basis: Array[Row, 8],
    mut plane: List[Float32],
    start: Int,
    stride: Int,
):
    """Turn coefficients into pixels: down the columns, then along the rows."""
    var columns = Array[Row, 8](fill=0.0)
    for v in range(8):
        var row = Row()
        for u in range(8):
            row[u] = block[v * 8 + u]
        for y in range(8):
            columns[y] += basis[v][y] * row
    for y in range(8):
        var pixels = Row(128.0)
        for u in range(8):
            pixels += columns[y][u] * basis[u]
        pixels = pixels.clamp(0.0, 255.0)
        for x in range(8):
            plane[start + y * stride + x] = pixels[x]


def _to_rgb(
    components: List[Component], width: Int, height: Int, is_rgb: Bool
) -> RgbImage:
    var h_max = 1
    var v_max = 1
    for c in components:
        h_max = max(h_max, c.h)
        v_max = max(v_max, c.v)
    var image = RgbImage(
        width, height, List[UInt8](length=width * height * 3, fill=0)
    )
    var rows: List[List[Float32]] = []
    for _ in range(len(components)):
        rows.append(List[Float32](length=width, fill=0.0))
    for y in range(height):
        for i in range(len(components)):
            _read_row(components[i], h_max, v_max, y, rows[i])
        for x in range(width):
            var r = rows[0][x]
            var g = r
            var b = r
            if len(components) == 3:
                g = rows[1][x]
                b = rows[2][x]
                if not is_rgb:  # brightness and two colour differences (JFIF)
                    var luma = r
                    var cb = g - 128.0
                    var cr = b - 128.0
                    r = luma + 1.402 * cr
                    g = luma - 0.344136 * cb - 0.714136 * cr
                    b = luma + 1.772 * cb
            var i = (y * width + x) * 3
            image.pixels[i] = UInt8(r.clamp(0.0, 255.0) + 0.5)
            image.pixels[i + 1] = UInt8(g.clamp(0.0, 255.0) + 0.5)
            image.pixels[i + 2] = UInt8(b.clamp(0.0, 255.0) + 0.5)
    return image^


def _read_row(
    c: Component, h_max: Int, v_max: Int, y: Int, mut row: List[Float32]
):
    """Row `y` of a plane at full size, interpolated if it is stored smaller."""
    if c.h == h_max and c.v == v_max:
        for x in range(len(row)):
            row[x] = c.plane[y * c.stride + x]
        return
    var y0, y1, down = _neighbours(y, c.v, v_max, c.height)
    for x in range(len(row)):
        var x0, x1, right = _neighbours(x, c.h, h_max, c.width)
        var top = (
            c.plane[y0 * c.stride + x0] * (1.0 - right)
            + c.plane[y0 * c.stride + x1] * right
        )
        var bottom = (
            c.plane[y1 * c.stride + x0] * (1.0 - right)
            + c.plane[y1 * c.stride + x1] * right
        )
        row[x] = top * (1.0 - down) + bottom * down


@always_inline
def _neighbours(
    i: Int, stored: Int, full: Int, size: Int
) -> Tuple[Int, Int, Float32]:
    """The two stored pixels around full-size pixel `i`, and the weight of the
    second. Both grids cover the same area, so their centres are offset."""
    var position = (Float32(i) + 0.5) * Float32(stored) / Float32(full) - 0.5
    var before = floor(position)
    return (
        max(Int(before), 0),
        min(Int(before) + 1, size - 1),
        position - before,
    )
