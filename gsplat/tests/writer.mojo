"""Writes COLMAP's binary files, for the tests."""

from std.sys import size_of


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
