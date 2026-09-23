# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
stray_format.py — Single source of truth for the Stray Scanner export format
and the coordinate/units conventions this pipeline normalizes it into.

STATUS MARKERS
--------------
    [VERIFIED]   Confirmed against a REAL Stray export.
                 Reference capture: `d6786a0ccf`, iPhone w/ LiDAR, 2026-07-20,
                 1775 frames, RGB 1920x1440, depth 256x192.
    [UNVERIFIED] Still an assumption. The reference capture could NOT test it
                 (see "POSE CONVENTION" below) — re-check on a capture with
                 real camera motion.

------------------------------------------------------------------------------
STRAY SCANNER EXPORT LAYOUT  (one folder per recording)
------------------------------------------------------------------------------
  <recording>/
    camera_matrix.csv     [VERIFIED] 3x3 pinhole intrinsics K at RGB resolution,
                          comma separated, 3 rows. NOTE: may have NO trailing
                          newline. In the reference capture this static K equals
                          the MEAN of the per-frame intrinsics to within 0.01%.
    odometry.csv          [VERIFIED] 15 columns — see below.
    imu.csv               [VERIFIED] timestamp, a_x, a_y, a_z, alpha_x, alpha_y,
                          alpha_z. Acceleration is in **g** (|a| ~= 1.0 at rest),
                          NOT m/s^2. Sampled faster than the camera.
    rgb.mp4               [VERIFIED] H.264, RGB resolution, ~60 fps.
    depth/000000.png ...  [VERIFIED] uint16 depth, one PNG per frame.
    confidence/000000.png [VERIFIED] uint8 ARKit confidence per frame.

odometry.csv  [VERIFIED — 15 columns, not 9]
    timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy,
    distortion_center_x, distortion_center_y

    * timestamp      : device UPTIME in seconds (e.g. 503430.25), not epoch.
    * frame          : zero-padded string ("000000").
    * (x, y, z)      : camera position, metres, ARKit world.
    * (qx,qy,qz,qw)  : orientation quaternion, **scalar-LAST** [VERIFIED by header].
    * (fx,fy,cx,cy)  : PER-FRAME intrinsics at RGB resolution. These VARY across
                       a capture because of autofocus — in the reference capture
                       fx ranged 1492.17..1530.09 (2.5% spread). Prefer these
                       over the static camera_matrix.csv.
    * distortion_*   : EMPTY in the reference capture. Treat as absent.

depth/*.png   [VERIFIED]
    * uint16 grayscale PNG, 256x192 (ARKit sceneDepth / LiDAR resolution).
    * Value = depth in MILLIMETRES. Confirmed metrically: an object at raw ~168
      unprojects to a physically correct size at 0.168 m.
    * 0 = no/invalid return. (The reference capture happened to contain none —
      do NOT assume zeros are absent in general.)
    * Depth is registered to the RGB camera; RGB was exactly 7.5x the depth
      resolution with identical aspect ratio, so aligning them is a pure
      intrinsic rescale — see rgb_K_to_depth_K().

confidence/*.png  [VERIFIED]
    * uint8 PNG, values {0,1,2} = ARKit ARConfidenceLevel {low, medium, high},
      same resolution as depth. Use as a per-pixel mask when fusing.

FRAME COUNTS  [VERIFIED — they can disagree]
    In the reference capture: odometry = 1775, depth = 1775, confidence = 1775,
    but rgb.mp4 decoded to 1774 frames. Off-by-one at the tail is normal (the
    encoder drops a trailing partial frame). The converter aligns by index from
    frame 0 and truncates to the minimum, recording the discrepancy.

------------------------------------------------------------------------------
POSE CONVENTION  [VERIFIED 2026-07-20 on orbit capture 089138aafe]
------------------------------------------------------------------------------
odometry.csv holds a CAMERA-TO-WORLD pose whose camera axes are ALREADY
OpenCV-style:

    +X right, +Y DOWN, +Z FORWARD  (the camera looks down its own +Z)

So NO axis flip is applied: T_c2w_opencv = T_arkit. Open3D's
volume.integrate(..., extrinsic=E) wants WORLD-TO-CAMERA, i.e.
E = inv(T_c2w_opencv). The world frame (+Y up, gravity-aligned, metric) is
left untouched.

This corrects an earlier assumption. We originally applied the textbook
ARKit/OpenGL -> OpenCV flip S = diag(1,-1,-1,1), which projected depth
BACKWARDS: every camera placed its points behind itself, scattering the scene
into a hollow shell around the orbit with a hole where the object should be.

Measured by scripts/resolve_pose_convention.py, which scores all four candidate
readings by cross-view point-cloud agreement on real data:

    hypothesis    pair agreement   points near orbit centre
    noflip            2.8 mm            10.5%     <-- CORRECT
    inv_flip          3.9 mm             9.3%
    flip              6.2 mm             0.0%     <-- the old, wrong assumption
    inv_noflip        6.5 mm             4.4%

Re-run that script on any new capture if reconstructions ever look mirrored,
inside-out, or hollow.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Format constants
# ----------------------------------------------------------------------------
DEPTH_SCALE_MM_PER_UNIT = 1000.0        # [VERIFIED] depth PNG value 1000 -> 1.0 m
DEFAULT_DEPTH_SIZE = (256, 192)         # [VERIFIED] (width, height) of LiDAR depth
CONFIDENCE_LEVELS = {0: "low", 1: "medium", 2: "high"}  # [VERIFIED]
FRAME_STEM_WIDTH = 6                     # [VERIFIED] zero-padded: 000000
IMU_ACCEL_UNITS = "g"                    # [VERIFIED] NOT m/s^2

# The textbook ARKit(OpenGL) -> OpenCV camera axis flip. Self-inverse.
# Kept because resolve_pose_convention.py tests it as one of the candidates.
ARKIT_TO_OPENCV_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])

# [VERIFIED 2026-07-20 on orbit capture 089138aafe]
# Stray Scanner's odometry.csv pose needs NO axis flip: it is already
# camera-to-world with OpenCV-style camera axes (+Z forward, +Y down).
# Measured by scripts/resolve_pose_convention.py, which scored all four
# candidate readings by cross-view point-cloud agreement:
#     noflip      2.8 mm   10.5% of points near the orbit centre   <-- WINNER
#     inv_flip    3.9 mm    9.3%
#     flip        6.2 mm    0.0%   <-- the old assumption: left a HOLE where
#     inv_noflip  6.5 mm    4.4%        the object should be
# Applying the flip projected depth backwards, scattering the scene into a
# hollow shell around the camera orbit instead of onto the object.
POSE_CAMERA_AXIS_CORRECTION = np.eye(4)

# Bump when the on-disk layout under processed/ changes.
INTERNAL_FORMAT_VERSION = "1.1.0"


@dataclass
class Intrinsics:
    """Pinhole intrinsics tied to a specific image resolution."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx],
             [0.0, self.fy, self.cy],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def to_dict(self) -> dict:
        return {
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "width": self.width, "height": self.height,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(d["fx"], d["fy"], d["cx"], d["cy"], d["width"], d["height"])


@dataclass
class Odometry:
    """Parsed odometry.csv."""
    timestamps: list[float]
    frame_ids: list[int]
    poses_arkit_c2w: np.ndarray            # (N,4,4)
    per_frame_K: np.ndarray | None         # (N,4) fx,fy,cx,cy at RGB res, or None

    def __len__(self) -> int:
        return len(self.poses_arkit_c2w)


# ----------------------------------------------------------------------------
# Intrinsics I/O + rescaling
# ----------------------------------------------------------------------------
def read_camera_matrix_csv(path: Path, width: int, height: int) -> Intrinsics:
    """Read Stray's camera_matrix.csv (3x3 K at RGB resolution).

    The CSV does not record which resolution it belongs to, so the caller passes
    the (width, height) measured from rgb.mp4. Tolerates a missing trailing
    newline and padding spaces.
    """
    rows = []
    with open(path, newline="") as f:
        for line in csv.reader(f):
            line = [c for c in line if c.strip() != ""]
            if line:
                rows.append([float(c) for c in line])
    K = np.array(rows, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"{path}: expected a 3x3 matrix, got shape {K.shape}")
    return Intrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
                      width=width, height=height)


def write_camera_matrix_csv(path: Path, K: Intrinsics) -> None:
    """Write a 3x3 K in Stray's plain-CSV style (synthetic generator)."""
    M = K.as_matrix()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        for r in M:
            w.writerow([repr(float(v)) for v in r])


def rgb_K_to_depth_K(rgb: Intrinsics, depth_w: int, depth_h: int) -> Intrinsics:
    """Scale RGB-resolution intrinsics down to the depth-map resolution.

    [VERIFIED] ARKit's sceneDepth shares the RGB camera's optical centre and
    axes; in the reference capture RGB was exactly 7.5x depth in both axes, so
    registration is a pure intrinsic rescale (no rotation/offset).
    """
    sx = depth_w / rgb.width
    sy = depth_h / rgb.height
    return Intrinsics(
        fx=rgb.fx * sx, fy=rgb.fy * sy,
        cx=rgb.cx * sx, cy=rgb.cy * sy,
        width=depth_w, height=depth_h,
    )


# ----------------------------------------------------------------------------
# Pose I/O + convention conversion
# ----------------------------------------------------------------------------
def quaternion_xyzw_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Scalar-LAST quaternion -> 3x3 rotation. Hand-rolled so the convention is
    explicit and auditable."""
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n == 0.0:
        raise ValueError("zero-norm quaternion")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def matrix_to_quaternion_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """3x3 rotation -> scalar-last quaternion (inverse of the above)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return float(qx), float(qy), float(qz), float(qw)


def read_odometry_csv(path: Path) -> Odometry:
    """Read Stray odometry.csv.

    Handles BOTH the 15-column real format (with per-frame intrinsics) and a
    minimal 9-column form. Poses are returned as ARKit camera-to-world matrices
    (NOT yet converted to OpenCV — call arkit_c2w_to_opencv_c2w).

    Empty trailing cells (the distortion_center_* columns are blank in real
    exports) are dropped, and a non-numeric header row is skipped.
    """
    timestamps: list[float] = []
    frames: list[int] = []
    poses: list[np.ndarray] = []
    per_frame: list[list[float]] = []
    saw_intrinsics = True

    with open(path, newline="") as f:
        for row in csv.reader(f):
            row = [c.strip() for c in row]
            row = [c for c in row if c != ""]      # drop blank distortion cells
            if not row:
                continue
            try:
                vals = [float(c) for c in row]     # "000000" parses fine
            except ValueError:
                continue                            # header line
            if len(vals) < 9:
                raise ValueError(
                    f"{path}: expected >=9 columns, got {len(vals)}: {row}")
            ts, frame, x, y, z, qx, qy, qz, qw = vals[:9]
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = quaternion_xyzw_to_matrix(qx, qy, qz, qw)
            T[:3, 3] = (x, y, z)
            timestamps.append(ts)
            frames.append(int(frame))
            poses.append(T)
            if len(vals) >= 13:
                per_frame.append(vals[9:13])        # fx, fy, cx, cy
            else:
                saw_intrinsics = False

    if not poses:
        raise ValueError(f"{path}: no numeric pose rows found")

    K = (np.array(per_frame, dtype=np.float64)
         if (saw_intrinsics and len(per_frame) == len(poses)) else None)
    return Odometry(timestamps, frames, np.stack(poses, axis=0), K)


def write_odometry_csv(path: Path, timestamps, frames, poses_arkit_c2w,
                       per_frame_K=None) -> None:
    """Write ARKit-convention camera-to-world poses as Stray odometry.csv.

    Writes the REAL 15-column layout when per_frame_K (an (N,4) array of
    fx,fy,cx,cy at RGB resolution) is supplied, so synthetic captures exercise
    the same parsing path as real ones. Exact inverse of read_odometry_csv.
    """
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if per_frame_K is not None:
            w.writerow(["timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw",
                        "fx", "fy", "cx", "cy",
                        "distortion_center_x", "distortion_center_y"])
        else:
            w.writerow(["timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw"])
        for i, (ts, fr, T) in enumerate(zip(timestamps, frames, poses_arkit_c2w)):
            qx, qy, qz, qw = matrix_to_quaternion_xyzw(T[:3, :3])
            x, y, z = T[:3, 3]
            row = [repr(ts), str(int(fr)).zfill(FRAME_STEM_WIDTH),
                   repr(float(x)), repr(float(y)), repr(float(z)),
                   repr(qx), repr(qy), repr(qz), repr(qw)]
            if per_frame_K is not None:
                fx, fy, cx, cy = per_frame_K[i]
                row += [repr(float(fx)), repr(float(fy)),
                        repr(float(cx)), repr(float(cy)), "", ""]
            w.writerow(row)


def arkit_c2w_to_opencv_c2w(T_arkit: np.ndarray) -> np.ndarray:
    """Stray odometry pose -> camera-to-world in OpenCV camera convention.

    [VERIFIED] This is the IDENTITY: Stray already writes an OpenCV-style
    camera-to-world pose, so no axis flip is applied. See
    POSE_CAMERA_AXIS_CORRECTION above for the measurement that established this.
    """
    return T_arkit @ POSE_CAMERA_AXIS_CORRECTION


def opencv_c2w_to_arkit_c2w(T_opencv: np.ndarray) -> np.ndarray:
    """Inverse of the above (the correction matrix is its own inverse)."""
    return T_opencv @ POSE_CAMERA_AXIS_CORRECTION


def opencv_c2w_to_extrinsic(T_c2w_opencv: np.ndarray) -> np.ndarray:
    """World-to-camera matrix that Open3D's integrate() expects."""
    return np.linalg.inv(T_c2w_opencv)


# ----------------------------------------------------------------------------
# Frame-stem helpers
# ----------------------------------------------------------------------------
def frame_stem(i: int) -> str:
    return str(i).zfill(FRAME_STEM_WIDTH)


if __name__ == "__main__":
    # Self-test: quaternion<->matrix and ARKit<->OpenCV round-trips.
    rng = np.random.default_rng(0)
    for _ in range(1000):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quaternion_xyzw_to_matrix(*q)
        q2 = np.array(matrix_to_quaternion_xyzw(R))
        assert np.allclose(q, q2, atol=1e-6) or np.allclose(q, -q2, atol=1e-6)
    T = np.eye(4)
    qn = np.array([0.1, 0.2, 0.3, 0.9]) / np.linalg.norm([0.1, 0.2, 0.3, 0.9])
    T[:3, :3] = quaternion_xyzw_to_matrix(*qn)
    T[:3, 3] = [1, 2, 3]
    assert np.allclose(opencv_c2w_to_arkit_c2w(arkit_c2w_to_opencv_c2w(T)), T)

    # odometry round-trip incl. per-frame intrinsics (15-column real layout)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "odometry.csv"
        Ks = np.array([[1519.9, 1519.9, 963.3, 722.8]])
        write_odometry_csv(p, [1.5], [0], T[None, ...], per_frame_K=Ks)
        od = read_odometry_csv(p)
        assert np.allclose(od.poses_arkit_c2w[0], T, atol=1e-9)
        assert od.per_frame_K is not None and np.allclose(od.per_frame_K, Ks)
        assert od.timestamps == [1.5] and od.frame_ids == [0]
        # 9-column form must still parse, with per_frame_K = None
        write_odometry_csv(p, [1.5], [0], T[None, ...])
        assert read_odometry_csv(p).per_frame_K is None
    print("stray_format self-test OK (incl. 15-column odometry round-trip)")
