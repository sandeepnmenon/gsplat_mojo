"""Saves and loads gaussians in the `.ply` format of the original 3DGS trainer.

It is what splat viewers and editors read. Values are stored as they are
trained, as log scales and logit opacities, so a saved model loads back exactly.
Two things differ from `GaussianModel`: rotations are (w, x, y, z), and the
colour coefficients above degree 0 are stored channel by channel.
"""

from std.sys import size_of
from max.gpu.host import DeviceContext

from gsplat_kernels.model import GaussianModel
from gsplat_kernels.optim import Parameter


def save_ply(path: String, model: GaussianModel) raises:
    var n = model.count
    var n_coeffs = len(model.sh.data) // (n * 3)
    # The original viewer needs this order, and the normals, which are zero.
    var names: List[String] = ["x", "y", "z", "nx", "ny", "nz"]
    names.extend(["f_dc_0", "f_dc_1", "f_dc_2"])
    for i in range((n_coeffs - 1) * 3):
        names.append(String("f_rest_", i))
    names.extend(["opacity", "scale_0", "scale_1", "scale_2"])
    names.extend(["rot_0", "rot_1", "rot_2", "rot_3"])

    var header = String("ply\nformat binary_little_endian 1.0\n")
    header += String("element vertex ", n, "\n")
    var column_of = Dict[String, Int]()
    for name in names:
        column_of[name] = len(column_of)
        header += String("property float ", name, "\n")
    header += "end_header\n"

    var row_size = len(names)
    var rows = List[Float32](length=n * row_size, fill=0.0)
    var params = model.parameters()
    var stored_as = _property_names(n_coeffs)
    for p in range(len(params)):
        ref properties = stored_as[p]
        var width = len(properties)
        with params[p].data.map_to_host() as values:
            for k in range(width):
                var column = column_of[properties[k]]
                for g in range(n):
                    rows[g * row_size + column] = values[g * width + k]

    with open(path, "w") as f:
        f.write(header)
        f.write_bytes(
            Span(
                unsafe_ptr=rows.unsafe_ptr().unsafe_bitcast[UInt8](),
                length=len(rows) * size_of[Float32](),
            )
        )


def load_ply(ctx: DeviceContext, path: String) raises -> GaussianModel:
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()

    # The header is lines of text.
    var n = 0
    var column_of = Dict[String, Int]()
    var start = 0
    var is_binary = False
    var element = String("")
    while True:
        var line_start = start
        while start < len(data) and data[start] != UInt8(ord("\n")):
            start += 1
        if start == len(data):
            raise Error(t"{path}: not a PLY file, or its header is cut short")
        var line = String(from_utf8=data[line_start:start])
        start += 1
        var words = line.split()
        if line_start == 0 and line.strip() != "ply":
            raise Error(t"{path}: not a PLY file")
        if len(words) == 0:
            continue
        if words[0] == "end_header":
            break
        elif words[0] == "format":
            is_binary = len(words) > 1 and words[1] == "binary_little_endian"
        elif words[0] == "element" and len(words) == 3:
            if words[1] == "vertex" and element != "":
                raise Error(t"{path}: vertices must come first")
            element = String(words[1])
            if element == "vertex":
                n = Int(words[2])
        elif words[0] == "property" and element == "vertex":
            if len(words) != 3 or (
                words[1] != "float" and words[1] != "float32"
            ):
                raise Error(t"{path}: not a float property: '{line}'")
            column_of[String(words[2])] = len(column_of)
    if not is_binary:
        raise Error(t"{path}: only binary_little_endian files are supported")

    var n_coeffs = 1
    while String("f_rest_", (n_coeffs - 1) * 3) in column_of:
        n_coeffs += 1
    var sh_degree = 0
    while (sh_degree + 1) * (sh_degree + 1) < n_coeffs:
        sh_degree += 1
    if (sh_degree + 1) * (sh_degree + 1) != n_coeffs:
        raise Error(t"{path}: the f_rest properties are not a whole SH degree")
    var row_bytes = len(column_of) * size_of[Float32]()
    if n < 1 or n > (len(data) - start) // max(row_bytes, 1):
        raise Error(t"{path}: too short for {n} gaussians")

    var params: List[Parameter] = []
    for properties in _property_names(n_coeffs):
        var width = len(properties)
        var param = Parameter(ctx, n * width)
        with param.data.map_to_host() as values:
            for k in range(width):
                if properties[k] not in column_of:
                    raise Error(
                        t"{path}: no property {properties[k]}, so this is not"
                        t" a gaussian splat"
                    )
                # The header can have any length, so nothing is aligned.
                var column = (
                    data.unsafe_ptr()
                    .unsafe_offset(start)
                    .unsafe_bitcast[Float32]()
                    .unsafe_offset(column_of[properties[k]])
                )
                for g in range(n):
                    values[g * width + k] = column.unsafe_offset(
                        g * len(column_of)
                    ).unsafe_load[alignment=1]()
        params.append(param^)

    # Some tools write zeros for a gaussian that is not rotated.
    with params[1].data.map_to_host() as quats:
        for g in range(n):
            var is_zero = True
            for k in range(4):
                is_zero = is_zero and quats[g * 4 + k] == 0.0
            if is_zero:
                quats[g * 4 + 3] = 1.0
    return GaussianModel(
        n,
        sh_degree,
        params[0].copy(),
        params[1].copy(),
        params[2].copy(),
        params[3].copy(),
        params[4].copy(),
    )


def _property_names(n_coeffs: Int) -> List[List[String]]:
    """The property that stores each value of each of `model.parameters()`."""
    var sh: List[String] = ["f_dc_0", "f_dc_1", "f_dc_2"]
    for i in range(n_coeffs - 1):
        for channel in range(3):
            sh.append(String("f_rest_", channel * (n_coeffs - 1) + i))
    return [
        ["x", "y", "z"],
        ["rot_1", "rot_2", "rot_3", "rot_0"],
        ["scale_0", "scale_1", "scale_2"],
        ["opacity"],
        sh^,
    ]
