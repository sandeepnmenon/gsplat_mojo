"""Matrix / quaternion utilities.

`Mat3` is a SIMD-backed value type: it is returned by value, stays in registers
inside GPU kernels, and carries no origin to outlive.

Quaternion layout is `(x, y, z, w)` -- the vector part in lanes 0..2 and the
scalar part in lane 3.
"""

from layout import ImmTileTensor

from gsplat_kernels.config import DTYPE, LayoutC44
from gsplat_kernels.vec import Vec3, Vec4


@fieldwise_init
struct Mat3(Copyable, ImplicitlyCopyable, Movable, Writable):
    """Row-major 3x3 matrix held in the first 9 lanes of a 16-wide SIMD."""

    var m: SIMD[DTYPE, 16]

    def __init__(out self):
        self.m = SIMD[DTYPE, 16](0.0)

    def __init__(out self, row0: Vec3, row1: Vec3, row2: Vec3):
        self = Self()
        comptime for c in range(3):
            self[0, c] = row0[c]
            self[1, c] = row1[c]
            self[2, c] = row2[c]

    def __getitem__(self, r: Int, c: Int) -> Float32:
        return self.m[r * 3 + c]

    def __setitem__(mut self, r: Int, c: Int, value: Float32):
        self.m[r * 3 + c] = value

    def row(self, r: Int) -> Vec3:
        return Vec3(self[r, 0], self[r, 1], self[r, 2])

    def __iadd__(mut self, rhs: Self):
        self.m += rhs.m

    def __mul__(self, v: Vec3) -> Vec3:
        """Matrix-vector product."""
        return Vec3(self.row(0).dot(v), self.row(1).dot(v), self.row(2).dot(v))

    def write_to(self, mut w: Some[Writer]):
        comptime for r in range(3):
            w.write(self[r, 0], " ", self[r, 1], " ", self[r, 2])
            comptime if r < 2:
                w.write("\n")


def quat_to_rotmat(q: Vec4) -> Mat3:
    """Convert a quaternion `(x, y, z, w)` to a rotation matrix."""
    var mat = Mat3()

    var q0 = q[0]
    var q1 = q[1]
    var q2 = q[2]
    var q3 = q[3]

    mat[0, 0] = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    mat[0, 1] = 2.0 * (q0 * q1 - q2 * q3)
    mat[0, 2] = 2.0 * (q0 * q2 + q1 * q3)
    mat[1, 0] = 2.0 * (q0 * q1 + q2 * q3)
    mat[1, 1] = 1.0 - 2.0 * (q0 * q0 + q2 * q2)
    mat[1, 2] = 2.0 * (q1 * q2 - q0 * q3)
    mat[2, 0] = 2.0 * (q0 * q2 - q1 * q3)
    mat[2, 1] = 2.0 * (q1 * q2 + q0 * q3)
    mat[2, 2] = 1.0 - 2.0 * (q0 * q0 + q1 * q1)
    return mat


def quat_to_rotmat_backward(quat: Vec4, d_mat: Mat3) -> Vec4:
    """Gradient of a quaternion, given that of its rotation matrix.

    The matrix is that of `quat` normalized, so `quat` may have any length and
    the gradient never points along it.
    """
    var q = quat.unit_vector()
    var x = q[0]
    var y = q[1]
    var z = q[2]
    var w = q[3]
    var xy = d_mat[0, 1] + d_mat[1, 0]
    var xz = d_mat[0, 2] + d_mat[2, 0]
    var yz = d_mat[1, 2] + d_mat[2, 1]
    var wx = d_mat[2, 1] - d_mat[1, 2]
    var wy = d_mat[0, 2] - d_mat[2, 0]
    var wz = d_mat[1, 0] - d_mat[0, 1]
    var d = 2.0 * Vec4(
        y * xy + z * xz + w * wx - 2.0 * x * (d_mat[1, 1] + d_mat[2, 2]),
        x * xy + z * yz + w * wy - 2.0 * y * (d_mat[0, 0] + d_mat[2, 2]),
        x * xz + y * yz + w * wz - 2.0 * z * (d_mat[0, 0] + d_mat[1, 1]),
        x * wx + y * wy + z * wz,
    )
    return (d - q * q.dot(d)) / quat.length()


def transpose(mat: Mat3) -> Mat3:
    var tmat = Mat3()
    comptime for r in range(3):
        comptime for c in range(3):
            tmat[r, c] = mat[c, r]
    return tmat


def matmul3x3(mat1: Mat3, mat2: Mat3) -> Mat3:
    var mat = Mat3()
    comptime for r in range(3):
        comptime for c in range(3):
            mat[r, c] = (
                mat1[r, 0] * mat2[0, c]
                + mat1[r, 1] * mat2[1, c]
                + mat1[r, 2] * mat2[2, c]
            )
    return mat


@fieldwise_init
struct SE3(Copyable, ImplicitlyCopyable, Movable):
    """A world -> camera pose: x_cam = rotation * x_world + translation."""

    var rotation: Mat3
    var translation: Vec3

    def camera_center(self) -> Vec3:
        """The camera position in world space."""
        return -(transpose(self.rotation) * self.translation)


def load_pose(viewmats: ImmTileTensor[DTYPE, LayoutC44, _], camera: Int) -> SE3:
    comptime assert viewmats.flat_rank == 3
    var rotation = Mat3()
    comptime for r in range(3):
        comptime for c in range(3):
            rotation[r, c] = viewmats[camera, r, c]
    return SE3(
        rotation,
        Vec3(
            viewmats[camera, 0, 3],
            viewmats[camera, 1, 3],
            viewmats[camera, 2, 3],
        ),
    )
