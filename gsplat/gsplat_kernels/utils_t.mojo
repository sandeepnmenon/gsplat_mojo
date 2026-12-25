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

    def __getitem__(self, r: Int, c: Int) -> Float32:
        return self.m[r * 3 + c]

    def __setitem__(mut self, r: Int, c: Int, value: Float32):
        self.m[r * 3 + c] = value

    @staticmethod
    def identity() -> Self:
        var out = Self()
        out[0, 0] = 1.0
        out[1, 1] = 1.0
        out[2, 2] = 1.0
        return out

    @staticmethod
    def diagonal(d0: Float32, d1: Float32, d2: Float32) -> Self:
        var out = Self()
        out[0, 0] = d0
        out[1, 1] = d1
        out[2, 2] = d2
        return out

    def row(self, r: Int) -> Vec3:
        return Vec3(self[r, 0], self[r, 1], self[r, 2])

    def col(self, c: Int) -> Vec3:
        return Vec3(self[0, c], self[1, c], self[2, c])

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
