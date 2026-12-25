"""A procedural 3DGS scene, written as a trainer-format PLY.

A torus knot above a checkered disc: 300,000 thin, surface-aligned gaussians
with degree-1 spherical harmonics. Every property is a pure function of the
gaussian index, so the file is reproducible, carries no third-party data, and
lets the caller check the loader against the values that went in.
"""

from std.math import cos, exp, floor, pi, sin, sqrt

from gsplat_kernels.vec import Vec3

comptime N_KNOT = 230000
comptime N_FLOOR = 70000
comptime N_SAMPLE = N_KNOT + N_FLOOR
comptime N_PROPS = 23
comptime N_REST = 9  # degree 1: three coefficients for each of three channels

comptime SH_C0: Float32 = 0.28209479177387814
comptime TUBE_RADIUS: Float32 = 0.24
comptime FLOOR_RADIUS: Float32 = 2.6
comptime FLOOR_Y: Float32 = 0.95  # +y is down


@fieldwise_init
struct SamplePoint(Copyable, Movable):
    """One gaussian, in the raw form the trainer stores."""

    var mean: Vec3
    var normal: Vec3
    var rgb: Vec3
    var logit: Float32
    var log_scale: Vec3

    def quat_wxyz(self) -> SIMD[DType.float32, 4]:
        """The rotation taking +z onto the normal, deliberately not unit."""
        var n = self.normal
        if n.z() < -0.9999:
            return SIMD[DType.float32, 4](0.0, 1.0, 0.0, 0.0)
        return SIMD[DType.float32, 4](1.0 + n.z(), -n.y(), n.x(), 0.0)


def _frac(x: Float64) -> Float32:
    return Float32(x - floor(x))


def _knot(phi: Float32) -> Vec3:
    var r = 1.0 + 0.42 * cos(3.0 * phi)
    return Vec3(r * cos(2.0 * phi), 0.45 * sin(3.0 * phi), r * sin(2.0 * phi))


def sample_point(g: Int) -> SamplePoint:
    # The R2 low-discrepancy sequence covers a surface evenly without an RNG.
    var a = _frac(Float64(g) * 0.7548776662466927)
    var b = _frac(Float64(g) * 0.5698402909980532)
    var tau = Float32(2.0 * pi)

    if g >= N_KNOT:
        var r = FLOOR_RADIUS * sqrt(a)
        var x = r * cos(tau * b)
        var z = r * sin(tau * b)
        var odd = (Int(floor(x * 2.5)) + Int(floor(z * 2.5))) % 2 != 0
        var shade = Float32(0.78) if odd else Float32(0.22)
        return SamplePoint(
            mean=Vec3(x, FLOOR_Y, z),
            normal=Vec3(0.0, -1.0, 0.0),
            rgb=Vec3(shade, shade, shade * 1.1),
            logit=3.0,
            log_scale=Vec3(-4.4, -4.5, -6.2),
        )

    var phi = tau * a
    var centre = _knot(phi)
    var tangent = (_knot(phi + 1e-2) - _knot(phi - 1e-2)).unit_vector()
    var side = tangent.cross(Vec3(0.0, 1.0, 0.0)).unit_vector()
    var up = side.cross(tangent)
    var normal = side * cos(tau * b) + up * sin(tau * b)
    return SamplePoint(
        mean=centre + normal * TUBE_RADIUS,
        normal=normal,
        rgb=Vec3(
            0.5 + 0.4 * cos(phi),
            0.5 + 0.4 * cos(phi - tau / 3.0),
            0.5 + 0.4 * cos(phi + tau / 3.0),
        ),
        logit=2.0 + 2.0 * b,
        log_scale=Vec3(-4.6, -5.0, -6.5),
    )


def sample_rest(p: SamplePoint, coeff: Int, channel: Int) -> Float32:
    """Degree-1 coefficient 0..2, chosen so each (coeff, channel) differs."""
    var axis = 1 if coeff == 0 else (2 if coeff == 1 else 0)
    return p.normal[axis] * (0.30 + 0.05 * Float32(channel))


def write_sample_ply(path: String) raises:
    var names = String("x y z f_dc_0 f_dc_1 f_dc_2 ")
    for i in range(N_REST):
        names += String("f_rest_") + String(i) + " "
    names += "opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"

    var header = String("ply\nformat binary_little_endian 1.0\n")
    header += "element vertex " + String(N_SAMPLE) + "\n"
    for name in names.split(" "):
        header += "property float " + String(name) + "\n"
    # The loader reads the payload as float32, so it has to be 4-byte aligned.
    var tail = String("end_header\n")
    var pad = String("comment ")
    while (
        header.byte_length() + pad.byte_length() + 1 + tail.byte_length()
    ) % 4 != 0:
        pad += "-"
    header += pad + "\n" + tail

    var data = List[Float32](capacity=N_SAMPLE * N_PROPS)
    for g in range(N_SAMPLE):
        var p = sample_point(g)
        comptime for k in range(3):
            data.append(p.mean[k])
        comptime for k in range(3):
            data.append((p.rgb[k] - 0.5) / SH_C0)
        # The trainer stores f_rest channel by channel.
        for ch in range(3):
            for c in range(3):
                data.append(sample_rest(p, c, ch))
        data.append(p.logit)
        comptime for k in range(3):
            data.append(p.log_scale[k])
        var q = p.quat_wxyz()
        comptime for k in range(4):
            data.append(q[k])

    var bytes = List[UInt8](capacity=len(data) * 4)
    var raw = data.unsafe_ptr().unsafe_bitcast[UInt8]()
    for i in range(len(data) * 4):
        bytes.append(raw[unsafe_offset=i])
    var f = open(path, "w")
    f.write(header)
    f.write_bytes(bytes)
    f.close()
