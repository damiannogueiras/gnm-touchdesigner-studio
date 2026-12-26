"""
GNM Body v4 Runtime & BlazePose DirectML Full-Body Tracker for TouchDesigner 2025+.

Implements Google's exact GNM Body v4 linear shape/expression model, skeletal PCA
proportion mapping, 64-joint bone-aligned FK, and 88-joint procedural swing-twist
deformation rig (matching gnm/shape/gnm_xnp.py & gnm_deformation_rig.py under Apache 2.0).

Body Landmark Detection Note:
Google's gnm-v4 / glr-v4 release currently ships the GNM Body *shape & rig model*
(gnm_body.npz) without an official Google body landmark detector. For live webcam,
video, or image tracking, this module pairs gnm_body.npz with MediaPipe BlazePose Full
ONNX (Apache 2.0) running locally via onnxruntime-directml.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


_EPS = 1e-8
_SMALL_HALF_ANGLE_SQ = 1e-5


def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    """Rodrigues formula: (..., 3) -> (..., 3, 3) float32 (with fast scalar 3-vec path)."""
    r = np.asarray(axis_angle, dtype=np.float32)
    if r.ndim == 1:
        rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
        n2 = rx * rx + ry * ry + rz * rz
        if n2 < 1e-12:
            return np.eye(3, dtype=np.float32)
        ang = math.sqrt(n2)
        inv = 1.0 / ang
        x, y, z = rx * inv, ry * inv, rz * inv
        s = math.sin(ang)
        c = math.cos(ang)
        oc = 1.0 - c
        return np.array(
            [
                [c + x * x * oc, x * y * oc - z * s, x * z * oc + y * s],
                [y * x * oc + z * s, c + y * y * oc, y * z * oc - x * s],
                [z * x * oc - y * s, z * y * oc + x * s, c + z * z * oc],
            ],
            dtype=np.float32,
        )
    norm_sq = np.sum(r * r, axis=-1, keepdims=True)
    angle = np.sqrt(np.maximum(norm_sq, _EPS))
    axis = r / angle
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]

    z = np.zeros_like(axis[..., 0])
    ax, ay, az = axis[..., 0], axis[..., 1], axis[..., 2]
    K = np.stack(
        [
            np.stack([z, -az, ay], axis=-1),
            np.stack([az, z, -ax], axis=-1),
            np.stack([-ay, ax, z], axis=-1),
        ],
        axis=-2,
    )
    I = np.broadcast_to(np.eye(3, dtype=np.float32), (*r.shape[:-1], 3, 3))
    return I + s * K + (1.0 - c) * (K @ K)


def rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Stable quaternion-based conversion: (..., 3, 3) -> (..., 3) float32 (fast scalar 3x3 path)."""
    if R.ndim == 2:
        m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
        m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
        m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
        tr = m00 + m11 + m22
        if tr > 0.0:
            s = math.sqrt(max(tr + 1.0, _EPS)) * 2.0
            w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            s = math.sqrt(max(1.0 + m00 - m11 - m22, _EPS)) * 2.0
            w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
        elif m11 > m22:
            s = math.sqrt(max(1.0 + m11 - m00 - m22, _EPS)) * 2.0
            w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
        else:
            s = math.sqrt(max(1.0 + m22 - m00 - m11, _EPS)) * 2.0
            w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
        if w < 0.0:
            w, x, y, z = -w, -x, -y, -z
        d = math.sqrt(x * x + y * y + z * z)
        if d > 1e-7:
            sc = 2.0 * math.atan2(d, w) / d
            return np.array([x * sc, y * sc, z * sc], dtype=np.float32)
        return np.array([2.0 * x, 2.0 * y, 2.0 * z], dtype=np.float32)
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    t1 = m00 + m11 + m22
    s1 = np.sqrt(np.maximum(t1 + 1.0, _EPS)) * 2.0
    w1, x1, y1, z1 = 0.25 * s1, (R[..., 2, 1] - R[..., 1, 2]) / s1, (R[..., 0, 2] - R[..., 2, 0]) / s1, (R[..., 1, 0] - R[..., 0, 1]) / s1

    s2 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, _EPS)) * 2.0
    w2, x2, y2, z2 = (R[..., 2, 1] - R[..., 1, 2]) / s2, 0.25 * s2, (R[..., 0, 1] + R[..., 1, 0]) / s2, (R[..., 0, 2] + R[..., 2, 0]) / s2

    s3 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, _EPS)) * 2.0
    w3, x3, y3, z3 = (R[..., 0, 2] - R[..., 2, 0]) / s3, (R[..., 0, 1] + R[..., 1, 0]) / s3, 0.25 * s3, (R[..., 1, 2] + R[..., 2, 1]) / s3

    s4 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, _EPS)) * 2.0
    w4, x4, y4, z4 = (R[..., 1, 0] - R[..., 0, 1]) / s4, (R[..., 0, 2] + R[..., 2, 0]) / s4, (R[..., 1, 2] + R[..., 2, 1]) / s4, 0.25 * s4

    c1 = t1 > 0
    c2 = (m00 > m11) & (m00 > m22)
    c3 = m11 > m22
    w = np.where(c1, w1, np.where(c2, w2, np.where(c3, w3, w4)))
    x = np.where(c1, x1, np.where(c2, x2, np.where(c3, x3, x4)))
    y = np.where(c1, y1, np.where(c2, y2, np.where(c3, y3, y4)))
    z = np.where(c1, z1, np.where(c2, z2, np.where(c3, z3, z4)))
    q = np.stack([x, y, z], axis=-1)
    flip = w < 0.0
    w = np.where(flip, -w, w)
    q = np.where(flip[..., None], -q, q)
    d = np.sqrt(np.maximum(np.sum(q * q, axis=-1, keepdims=True), 0.0))
    alpha = np.arctan2(d, w[..., None])
    safe_d = np.where(d > 1e-7, d, 1.0)
    scale = np.where(d > 1e-7, alpha / safe_d, 1.0)
    return (2.0 * scale * q).astype(np.float32)


def twist_angles(rotations_world: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Exact Google gnm_deformation_rig.twist_angles (Taylor-guarded double cover)."""
    r = rotations_world
    half_sq = 0.25 * np.sum(r * r, axis=-1)
    is_small = half_sq <= _SMALL_HALF_ANGLE_SQ
    safe_sq = np.where(is_small, 1.0, half_sq)
    h = np.sqrt(safe_sq)
    real_sm = 1.0 - half_sq * (0.5 - half_sq / 24.0)
    real = np.where(is_small, real_sm, np.cos(h))
    imag_sm = 0.5 * (1.0 - half_sq * (1.0 / 6.0 - half_sq / 120.0))
    imag = np.where(is_small, imag_sm, 0.5 * np.sin(h) / h)
    along = imag * np.sum(r * axes, axis=-1)
    return (2.0 * np.arctan2(along, real)).astype(np.float32)


def shortest_arc_rotmat(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation matrix aligning unit direction v_from to v_to."""
    a = v_from / max(1e-7, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-7, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99999:
        # 180 deg around arbitrary orthogonal axis
        orth = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(a[0]) > 0.9:
            orth = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis = np.cross(a, orth)
        axis /= max(1e-7, float(np.linalg.norm(axis)))
        return axis_angle_to_rotmat(axis * math.pi)
    c = np.cross(a, b)
    s_mat = np.array(
        [[0.0, -c[2], c[1]], [c[2], 0.0, -c[0]], [-c[1], c[0], 0.0]],
        dtype=np.float32,
    )
    return (np.eye(3, dtype=np.float32) + s_mat + (s_mat @ s_mat) * (1.0 / (1.0 + dot))).astype(np.float32)


def euler_deg_to_rotmat(rx: float, ry: float, rz: float) -> np.ndarray:
    """XYZ Euler degrees -> 3x3 rotation matrix."""
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Ry @ Rx @ Rz).astype(np.float32)


def _clamp_vec_norm(v: np.ndarray, max_rad: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > max_rad:
        return v * (max_rad / n)
    return v


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 4) unit quaternion (w, x, y, z) with w >= 0."""
    norm = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * norm
    safe_n = np.where(norm > 1e-7, norm, 1.0)
    scale = np.where(norm > 1e-7, np.sin(half) / safe_n, 0.5)
    w = np.cos(half)
    xyz = aa * scale
    q = np.concatenate([w, xyz], axis=-1).astype(np.float32)
    flip = q[..., 0:1] < 0.0
    return np.where(flip, -q, q)


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """(..., 4) unit quaternion (w, x, y, z) -> (..., 3) axis-angle."""
    qn = q / np.maximum(1e-8, np.linalg.norm(q, axis=-1, keepdims=True))
    flip = qn[..., 0:1] < 0.0
    qn = np.where(flip, -qn, qn)
    w = np.clip(qn[..., 0:1], -1.0, 1.0)
    xyz = qn[..., 1:4]
    s = np.linalg.norm(xyz, axis=-1, keepdims=True)
    safe_s = np.where(s > 1e-7, s, 1.0)
    angle = 2.0 * np.arctan2(s, w)
    return np.where(s > 1e-7, xyz * (angle / safe_s), 2.0 * xyz).astype(np.float32)


def _signed_twist_around_axis(cur_vec: np.ndarray, tgt_vec: np.ndarray, axis: np.ndarray) -> float:
    """Signed angle in [-pi, pi] rotating cur_vec onto tgt_vec around unit axis."""
    u = axis / max(1e-7, float(np.linalg.norm(axis)))
    a = cur_vec - float(np.dot(cur_vec, u)) * u
    b = tgt_vec - float(np.dot(tgt_vec, u)) * u
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-5 or nb < 1e-5:
        return 0.0
    a /= na
    b /= nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    s = float(np.dot(np.cross(a, b), u))
    return math.atan2(s, c)


class QuatOneEuroFilter:
    """
    Velocity-adaptive One-Euro Filter operating per-joint in unit quaternion space
    with shortest-hemisphere NLERP. Eliminates idle jitter while keeping near-zero
    phase lag on fast waves, sprints, and kicks.
    """

    def __init__(self, num_joints: int = 64, fps: float = 30.0):
        self.num_joints = num_joints
        self.dt = 1.0 / max(1.0, fps)
        self.q_prev: np.ndarray | None = None
        self.vel_prev: np.ndarray | None = None

    def reset(self) -> None:
        self.q_prev = None
        self.vel_prev = None

    @staticmethod
    def _alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(0.05, cutoff_hz))
        return 1.0 / (1.0 + tau / dt)

    def filter(self, rot_aa: np.ndarray, smoothing: float) -> np.ndarray:
        if smoothing <= 1e-4:
            self.q_prev = axis_angle_to_quat(rot_aa)
            self.vel_prev = np.zeros(self.num_joints, dtype=np.float32)
            return rot_aa

        q_curr = axis_angle_to_quat(rot_aa)
        if self.q_prev is None:
            self.q_prev = q_curr.copy()
            self.vel_prev = np.zeros(self.num_joints, dtype=np.float32)
            return rot_aa

        # Align hemisphere for shortest geodesic path
        dots = np.sum(self.q_prev * q_curr, axis=-1, keepdims=True)
        q_curr = np.where(dots < 0.0, -q_curr, q_curr)
        abs_dot = np.clip(np.abs(dots[:, 0]), 0.0, 1.0)

        # Angular velocity (rad/s) per joint
        ang_step = 2.0 * np.arccos(abs_dot)
        vel_raw = ang_step / self.dt
        a_d = float(self._alpha(2.5, self.dt))
        vel = a_d * vel_raw + (1.0 - a_d) * self.vel_prev
        self.vel_prev = vel.astype(np.float32)

        # Map UI smoothing [0..0.92] -> (min_cutoff_hz, beta)
        s = float(np.clip(smoothing, 0.0, 0.95))
        min_cutoff = max(0.35, 4.8 * (1.0 - s) ** 1.45)
        beta = max(0.05, 1.15 * (1.0 - 0.65 * s))
        fc = min_cutoff + beta * vel
        alpha = self._alpha(fc, self.dt)[:, None].astype(np.float32)

        q_out = (1.0 - alpha) * self.q_prev + alpha * q_curr
        q_out /= np.maximum(1e-8, np.linalg.norm(q_out, axis=-1, keepdims=True))
        self.q_prev = q_out
        return quat_to_axis_angle(q_out)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class GNMBodyEngine:
    """Fast real-time evaluator for Google GNM v4 Body (37,105 verts, 88 LBS joints)."""

    TEX_W = 256
    TEX_H = 145

    def __init__(self, weights_path: str | Path, assets_dir: str | Path):
        self.weights_path = Path(weights_path)
        self.assets_dir = Path(assets_dir)
        d = np.load(self.weights_path, allow_pickle=True)

        self.template_verts = d["template_vertex_positions"].astype(np.float32)          # (37105, 3)
        self.template_joints = d["template_joint_positions"].astype(np.float32)          # (64, 3)
        self.joint_names = [str(x) for x in d["joint_names"]]
        self.joint_idx = {n: i for i, n in enumerate(self.joint_names)}
        self.joint_parents = [int(x) for x in d["joint_parent_indices"]]
        self.num_joints = len(self.joint_names)
        self.num_verts = self.template_verts.shape[0]

        self.bone_orientations = d["bone_aligned_template_joint_orientations"].astype(np.float32)  # (64, 3, 3)
        self.bone_axes = self.bone_orientations[:, :, 2].copy()                                    # (64, 3)

        # Deformation rig (88 joints: 64 control + 24 twist helpers)
        self.ctrl_idx = d["deformation_rig/control_joint_indices"].astype(np.int32)
        self.twist_driver = d["deformation_rig/twist_driver_indices"].astype(np.int32)
        self.twist_frac = d["deformation_rig/twist_fractions"].astype(np.float32)
        self.has_driver = self.twist_driver >= 0
        self.followed_idx = self.ctrl_idx[self.has_driver]
        self.driver_idx = self.twist_driver[self.has_driver]
        self.is_self_driven = (self.driver_idx == self.followed_idx).astype(np.float32)
        self.twist_scales = self.twist_frac[self.has_driver] - self.is_self_driven
        self.output_idx = np.where(
            self.has_driver,
            self.num_joints + np.cumsum(self.has_driver, dtype=np.int32) - 1,
            self.ctrl_idx,
        )
        self.num_deform_joints = int(len(self.ctrl_idx))

        # Linear identity & expression bases
        self.identity_names = [str(x) for x in d["identity_names"]]
        self.id_name_to_idx = {n: i for i, n in enumerate(self.identity_names)}
        self.skel_map = d["skeletal_pca_mapping"].astype(np.float32)      # (61, 61)
        self.skel_stds = np.linalg.norm(self.skel_map, axis=0).astype(np.float32)
        self.v_id_basis = d["vertex_identity_basis"].astype(np.float32)   # (352, 37105, 3)
        self.j_id_basis = d["joint_identity_basis"].astype(np.float32)    # (352, 64, 3)
        self.expr_basis = d["expression_basis"].astype(np.float32)        # (383, 37105, 3)
        self.expr_names = [str(x) for x in d["expression_names"]]

        # Precompute flat matrices for BLAS speed when shape changes
        self._v_id_flat = self.v_id_basis.reshape(len(self.identity_names), -1)  # (352, 111315)
        self._j_id_flat = self.j_id_basis.reshape(len(self.identity_names), -1)  # (352, 192)
        self._expr_flat = self.expr_basis.reshape(len(self.expr_names), -1)      # (383, 111315)

        # Precompute foot vertices for ground planting
        vgn = [str(x) for x in d["vertex_group_names"]]
        if "feet_bases" in vgn:
            self.feet_mask = d["vertex_groups"][vgn.index("feet_bases")] > 0.5
        else:
            self.feet_mask = self.template_verts[:, 1] < 0.08
        self.feet_joint_ids = [
            self.joint_idx["left_foot"],
            self.joint_idx["right_foot"],
            self.joint_idx["left_toe_base"],
            self.joint_idx["right_toe_base"],
        ]

        # Precompute rest bone vectors for BlazePose retargeting
        self.rest_dirs: dict[tuple[str, str], np.ndarray] = {}
        pairs = [
            ("spine_1", "spine_3"),
            ("spine_3", "neck"),
            ("neck", "head"),
            ("left_shoulder", "left_arm"),
            ("left_arm", "left_elbow"),
            ("left_elbow", "left_hand"),
            ("right_shoulder", "right_arm"),
            ("right_arm", "right_elbow"),
            ("right_elbow", "right_hand"),
            ("left_leg", "left_knee"),
            ("left_knee", "left_foot"),
            ("left_foot", "left_toe_base"),
            ("right_leg", "right_knee"),
            ("right_knee", "right_foot"),
            ("right_foot", "right_toe_base"),
        ]
        for a, b in pairs:
            v = self.template_joints[self.joint_idx[b]] - self.template_joints[self.joint_idx[a]]
            self.rest_dirs[(a, b)] = (v / max(1e-7, float(np.linalg.norm(v)))).astype(np.float32)

        # Cached state
        self._last_id_sig: tuple[float, ...] | None = None
        self._last_expr_sig: tuple[float, ...] | None = None
        self.bind_verts = self.template_verts.copy()
        self.bind_joints = self.template_joints.copy()
        self.bind_tex = np.zeros((self.TEX_H, self.TEX_W, 4), dtype=np.float32)
        self.bind_tex_dirty = True
        self._refresh_bind_tex()

        self.identity = np.zeros(len(self.identity_names), dtype=np.float32)
        self.expression = np.zeros(len(self.expr_names), dtype=np.float32)
        self.rand_seed_id = np.zeros(len(self.identity_names), dtype=np.float32)
        self.skin_mat_tex = np.zeros((3, self.num_deform_joints, 4), dtype=np.float32)
        self.world_joints = self.template_joints.copy()
        self.last_rotations_world = np.zeros((self.num_joints, 3), dtype=np.float32)

    def _refresh_bind_tex(self) -> None:
        buf = np.zeros((self.TEX_W * self.TEX_H, 4), dtype=np.float32)
        buf[: self.num_verts, :3] = self.bind_verts
        buf[: self.num_verts, 3] = 1.0
        # Row 0 = bottom in TD scriptTOP.copyNumpyArray (OpenGL bottom-up)
        self.bind_tex = buf.reshape(self.TEX_H, self.TEX_W, 4)
        self.bind_tex_dirty = True

    def randomize_identity(self, seed: int | None = None, strength: float = 1.0) -> None:
        rng = np.random.default_rng(seed)
        vec = np.zeros(len(self.identity_names), dtype=np.float32)
        z_skel = rng.standard_normal(61).astype(np.float32) * strength
        vec[0:61] = z_skel @ self.skel_map
        for lo, hi in ((61, 161), (161, 261), (341, 349)):
            vec[lo:hi] = rng.standard_normal(hi - lo).astype(np.float32) * (0.75 * strength)
        self.rand_seed_id = vec
        self._last_id_sig = None

    def clear_random_identity(self) -> None:
        self.rand_seed_id.fill(0.0)
        self._last_id_sig = None

    def update_bind_pose(self, identity: np.ndarray, expression: np.ndarray) -> bool:
        """Recomputes bind vertices/joints only when identity or expression actually changed."""
        id_sig = tuple(np.round(identity, 4).tolist())
        expr_sig = tuple(np.round(expression, 4).tolist())
        if id_sig == self._last_id_sig and expr_sig == self._last_expr_sig:
            return False

        self._last_id_sig = id_sig
        self._last_expr_sig = expr_sig
        self.identity = identity.astype(np.float32, copy=True)
        self.expression = expression.astype(np.float32, copy=True)

        v = self.template_verts.copy()
        j = self.template_joints.copy()

        nz_id = np.flatnonzero(np.abs(self.identity) > 1e-5)
        if nz_id.size > 0:
            v_delta = self.identity[nz_id] @ self._v_id_flat[nz_id]
            j_delta = self.identity[nz_id] @ self._j_id_flat[nz_id]
            v = v + v_delta.reshape(self.num_verts, 3)
            j = j + j_delta.reshape(self.num_joints, 3)

        nz_ex = np.flatnonzero(np.abs(self.expression) > 1e-5)
        if nz_ex.size > 0:
            e_delta = self.expression[nz_ex] @ self._expr_flat[nz_ex]
            v = v + e_delta.reshape(self.num_verts, 3)

        self.bind_verts = v.astype(np.float32)
        self.bind_joints = j.astype(np.float32)
        self._refresh_bind_tex()
        return True

    def build_identity_vector(self, pars: dict[str, float]) -> np.ndarray:
        """Map UI macro proportion controls + PCA sliders into GNM Body's 352-dim identity."""
        vec = self.rand_seed_id.copy()

        # Correlated skeletal PCA modes (first 6 latents)
        z = np.zeros(61, dtype=np.float32)
        for k in range(6):
            z[k] = float(pars.get(f"Skelpca{k}", 0.0))
        if np.any(z):
            vec[0:61] += z @ self.skel_map

        def add_bones(names: list[str], delta: float) -> None:
            if abs(delta) < 1e-6:
                return
            for n in names:
                idx = self.id_name_to_idx.get(n)
                if idx is not None:
                    vec[idx] += delta

        # Macro anatomical bone lengths (0.0 = template, +0.3 = +30%, -0.3 = -30%)
        overall = float(pars.get("Heightscale", 0.0))
        torso = overall + float(pars.get("Torsoheight", 0.0))
        arm = overall + float(pars.get("Armlength", 0.0))
        leg = overall + float(pars.get("Leglength", 0.0))
        shoulder = float(pars.get("Shoulderwidth", 0.0))
        head_s = float(pars.get("Headscale", 0.0))
        hand_s = float(pars.get("Handscale", 0.0))
        foot_s = float(pars.get("Footscale", 0.0))

        add_bones(["skel_spine_1", "skel_spine_2", "skel_spine_3", "skel_neck"], torso)
        add_bones(["skel_head"], head_s)
        add_bones(["skel_left_shoulder", "skel_right_shoulder"], shoulder)
        add_bones(["skel_left_arm", "skel_right_arm", "skel_left_elbow", "skel_right_elbow"], arm)
        add_bones(["skel_left_hand", "skel_right_hand"], hand_s)
        for side in ("left", "right"):
            for finger in ("thumb", "index", "middle", "ring", "pinky"):
                add_bones([f"skel_{side}_hand_{finger}_{k}" for k in (1, 2, 3, 4)], hand_s)
        add_bones(["skel_left_leg", "skel_right_leg", "skel_left_knee", "skel_right_knee"], leg)
        add_bones(["skel_left_foot", "skel_right_foot", "skel_left_toe_base", "skel_right_toe_base"], foot_s)

        # Residual body, face, hand, teeth, eyes PCA modes
        for k in range(6):
            vec[61 + k] += float(pars.get(f"Bodyid{k}", 0.0))
        for k in range(4):
            vec[161 + k] += float(pars.get(f"Faceid{k}", 0.0))
        for k in range(2):
            vec[341 + k] += float(pars.get(f"Handid{k}", 0.0))
        vec[261] += float(pars.get("Teethid0", 0.0))
        vec[349] += float(pars.get("Eyesid0", 0.0))

        return vec

    def compute_skin_transforms(
        self,
        rotations_world: np.ndarray,
        translation: np.ndarray,
        ground_plant: bool = True,
    ) -> np.ndarray:
        """
        Exact Google 64-joint FK + 88-joint procedural swing-twist LBS matrices.
        Returns skin_mat_tex of shape (3, 88, 4) float32 for GPU glslPOP.
        Row 0: [R00, R01, R02, tx]
        Row 1: [R10, R11, R12, ty]
        Row 2: [R20, R21, R22, tz]
        where p_world = M @ p_bind directly!
        """
        R_local = axis_angle_to_rotmat(rotations_world)  # (64, 3, 3)
        j_bind = self.bind_joints                        # (64, 3)

        # Forward kinematics (tree order verified: parent < child for all 64 joints)
        T_world = np.zeros((self.num_joints, 4, 4), dtype=np.float32)
        T_world[:, 3, 3] = 1.0
        T_world[0, :3, :3] = R_local[0]
        T_world[0, :3, 3] = j_bind[0] + translation

        for ji in range(1, self.num_joints):
            pi = self.joint_parents[ji]
            loc_t = j_bind[ji] - j_bind[pi]
            # T_world[ji] = T_world[pi] @ [R_local[ji] | loc_t]
            Rp = T_world[pi, :3, :3]
            T_world[ji, :3, :3] = Rp @ R_local[ji]
            T_world[ji, :3, 3] = Rp @ loc_t + T_world[pi, :3, 3]

        # Ground-plant lowest foot joint/sole to y = 0
        if ground_plant:
            min_y = min(float(T_world[fi, 1, 3]) for fi in self.feet_joint_ids)
            # Rest foot joint sits ~0.065m above sole (approx template foot_joint y)
            rest_foot_y = min(float(j_bind[fi, 1]) for fi in self.feet_joint_ids)
            rest_sole_min = float(self.bind_verts[:, 1].min())
            sole_offset = max(0.0, rest_foot_y - rest_sole_min)
            shift_y = -(min_y - sole_offset)
            T_world[:, 1, 3] += shift_y

        self.world_joints = T_world[:, :3, 3].copy()

        # 88-joint procedural swing-twist helper transforms (exact gnm_deformation_rig.py)
        axes = self.bone_axes[self.followed_idx]
        drv_rot = rotations_world[self.driver_idx]
        drv_twists = twist_angles(drv_rot, axes)
        twists = self.twist_scales * drv_twists
        twist_mats = axis_angle_to_rotmat(axes * twists[:, None])  # (K, 3, 3)

        followed_T = T_world[self.followed_idx].copy()
        followed_T[:, :3, :3] = followed_T[:, :3, :3] @ twist_mats
        combined = np.concatenate([T_world, followed_T], axis=0)
        deform_T = combined[self.output_idx]  # (88, 4, 4)

        # Skinning transform: R_d @ (p - j_bind[ctrl[d]]) + t_d = R_d @ p + (t_d - R_d @ j_bind[ctrl[d]])
        R_d = deform_T[:, :3, :3]
        t_d = deform_T[:, :3, 3]
        j_c = j_bind[self.ctrl_idx]
        t_skin = t_d - (R_d @ j_c[..., None])[..., 0]

        # Pack into (3, 88, 4) float32 image (bottom-up rows 0, 1, 2)
        self.skin_mat_tex[0, :, :3] = R_d[:, 0, :]
        self.skin_mat_tex[0, :, 3] = t_skin[:, 0]
        self.skin_mat_tex[1, :, :3] = R_d[:, 1, :]
        self.skin_mat_tex[1, :, 3] = t_skin[:, 1]
        self.skin_mat_tex[2, :, :3] = R_d[:, 2, :]
        self.skin_mat_tex[2, :, 3] = t_skin[:, 2]
        self.last_rotations_world = rotations_world.copy()
        return self.skin_mat_tex


class BlazePoseTracker:
    """
    Real-time MediaPipe BlazePose Full ONNX DirectML tracker.
    Maps 33 3D world landmarks -> GNM Body 64-joint world-aligned axis-angle rotations.
    """

    # MediaPipe BlazePose landmark indices
    NOSE = 0
    L_EAR, R_EAR = 7, 8
    L_SHOULDER, R_SHOULDER = 11, 12
    L_ELBOW, R_ELBOW = 13, 14
    L_WRIST, R_WRIST = 15, 16
    L_PINKY, R_PINKY = 17, 18
    L_INDEX, R_INDEX = 19, 20
    L_THUMB, R_THUMB = 21, 22
    L_HIP, R_HIP = 23, 24
    L_KNEE, R_KNEE = 25, 26
    L_ANKLE, R_ANKLE = 27, 28
    L_HEEL, R_HEEL = 29, 30
    L_FOOT_IDX, R_FOOT_IDX = 31, 32

    def __init__(self, weights_dir: str | Path, deps_dir: str | Path | None = None):
        import sys
        if deps_dir is not None and str(deps_dir) not in sys.path:
            sys.path.insert(0, str(deps_dir))
        import onnxruntime as ort

        wdir = Path(weights_dir)
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.det_sess = ort.InferenceSession(str(wdir / "pose_detection.onnx"), providers=providers)
        self.lm_sess = ort.InferenceSession(str(wdir / "pose_landmarks_detector_full.onnx"), providers=providers)
        self.det_in = self.det_sess.get_inputs()[0].name
        self.lm_in = self.lm_sess.get_inputs()[0].name
        self.provider = self.lm_sess.get_providers()[0]
        self.anchors = np.loadtxt(str(wdir / "anchors.csv"), delimiter=",", dtype=np.float32)  # (2254, 4)
        self.prev_rot: np.ndarray | None = None
        self.quat_filter = QuatOneEuroFilter(num_joints=64, fps=30.0)
        self.last_score = 0.0
        self.last_lm_2d: np.ndarray | None = None
        self.last_lm_world: np.ndarray | None = None
        self.last_vis: np.ndarray | None = None
        # Temporal smooth rotated ROI & scene-cut tracking (MediaPipe official pipeline)
        self._roi_state: tuple[float, float, float, float] | None = None
        self._last_good_roi: tuple[float, float, float, float] | None = None
        self._prev_thumb: np.ndarray | None = None
        self._last_img_wh: tuple[int, int] = (1280, 720)
        # Precomputed gentle pitch-leveling matrix (-5.5 deg around X fixes BlazePose shin/torso pitch bias)
        rad_p = math.radians(-5.5)
        cp, sp = math.cos(rad_p), math.sin(rad_p)
        self._pitch_rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)

    def reset_temporal(self) -> None:
        self.prev_rot = None
        self.quat_filter.reset()
        self._roi_state = None
        self._last_good_roi = None
        self._prev_thumb = None

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    @classmethod
    def _lerp_angle(cls, a0: float, a1: float, t: float) -> float:
        return cls._wrap_angle(a0 + cls._wrap_angle(a1 - a0) * t)

    def detect_roi(self, rgb_u8: np.ndarray) -> tuple[float, float, float, float, float]:
        """Run BlazePose SSD detector -> (cx, cy, size, angle_rad, score) in pixel space."""
        H, W = rgb_u8.shape[:2]
        side = max(H, W)
        pad_x = (side - W) // 2
        pad_y = (side - H) // 2
        sq = np.zeros((side, side, 3), dtype=np.uint8)
        sq[pad_y : pad_y + H, pad_x : pad_x + W] = rgb_u8
        inp = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        inp = (inp / 127.5 - 1.0)[None, ...]

        boxes_raw, scores_raw = self.det_sess.run(None, {self.det_in: inp})
        scores = _sigmoid(scores_raw[0, :, 0])
        best = int(np.argmax(scores))
        best_score = float(scores[best])
        if best_score < 0.30:
            return W * 0.5, H * 0.5, side * 0.85, 0.0, best_score

        b = boxes_raw[0, best]
        ax, ay = self.anchors[best, 0] * 224.0, self.anchors[best, 1] * 224.0
        kp0_x, kp0_y = (ax + b[4]) / 224.0, (ay + b[5]) / 224.0   # mid-hip
        kp1_x, kp1_y = (ax + b[6]) / 224.0, (ay + b[7]) / 224.0   # full-body top/scale
        dx, dy = kp1_x - kp0_x, kp1_y - kp0_y
        radius = math.sqrt(dx * dx + dy * dy) * side * 1.28
        roi_size = max(side * 0.30, min(side * 1.35, radius * 2.0))
        angle = math.atan2(dx, -dy)

        cx = kp0_x * side - pad_x
        cy = kp0_y * side - pad_y
        return float(cx), float(cy), float(roi_size), float(angle), best_score

    def _roi_from_landmarks(self, lm_2d: np.ndarray, W: int, H: int) -> tuple[float, float, float, float] | None:
        """Compute smooth rotated square ROI in pixel coordinates from previous frame's 2D landmarks."""
        px = lm_2d[:, 0] * float(W)
        py = lm_2d[:, 1] * float(H)
        cx = 0.5 * (px[self.L_HIP] + px[self.R_HIP])
        cy = 0.5 * (py[self.L_HIP] + py[self.R_HIP])
        sx = 0.5 * (px[self.L_SHOULDER] + px[self.R_SHOULDER])
        sy = 0.5 * (py[self.L_SHOULDER] + py[self.R_SHOULDER])
        dx, dy = sx - cx, sy - cy
        angle = math.atan2(dx, -dy) if math.hypot(dx, dy) > 8.0 else 0.0
        key_ids = (self.NOSE, self.L_SHOULDER, self.R_SHOULDER, self.L_ELBOW, self.R_ELBOW, self.L_WRIST, self.R_WRIST, self.L_KNEE, self.R_KNEE, self.L_ANKLE, self.R_ANKLE, self.L_FOOT_IDX, self.R_FOOT_IDX)
        dists = [math.hypot(float(px[k] - cx), float(py[k] - cy)) for k in key_ids]
        radius = max(dists) * 1.42
        roi_size = max(float(W) * 0.68, min(max(W, H) * 1.35, radius * 2.0))
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(roi_size)):
            return None
        return float(cx), float(cy), float(roi_size), float(angle)

    def _run_lm_rotated(
        self, rgb_u8: np.ndarray, cx: float, cy: float, roi_size: float, angle: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run BlazePose landmark net on a rotated square crop (handles cartwheels, handstands, floor rolls)."""
        H, W = rgb_u8.shape[:2]
        half = roi_size * 0.5
        ca, sa = math.cos(angle), math.sin(angle)
        ux, uy = ca * half, sa * half
        vx, vy = -sa * half, ca * half
        src_pts = np.array(
            [[cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy], [cx - ux + vx, cy - uy + vy]],
            dtype=np.float32,
        )
        dst_pts = np.array([[0.0, 0.0], [255.0, 0.0], [0.0, 255.0]], dtype=np.float32)
        M = cv2.getAffineTransform(src_pts, dst_pts)
        M_inv = cv2.invertAffineTransform(M)
        crop = cv2.warpAffine(rgb_u8, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        inp = (crop.astype(np.float32) / 255.0)[None, ...]

        outs = self.lm_sess.run(None, {self.lm_in: inp})
        lm_raw = outs[0][0].reshape(-1, 5)[:33]
        flag = float(outs[1][0, 0])
        world_raw = outs[4][0].reshape(-1, 3)[:33]

        px, py = lm_raw[:, 0], lm_raw[:, 1]
        img_x = (M_inv[0, 0] * px + M_inv[0, 1] * py + M_inv[0, 2]) / max(1.0, float(W))
        img_y = (M_inv[1, 0] * px + M_inv[1, 1] * py + M_inv[1, 2]) / max(1.0, float(H))
        lm_2d = np.stack([img_x, img_y], axis=-1).astype(np.float32)

        world_c = np.stack([world_raw[:, 0], -world_raw[:, 1], -world_raw[:, 2]], axis=-1).astype(np.float32)
        world_c = (world_c @ self._pitch_rx.T).astype(np.float32)
        world_c[:, 2] *= 0.88

        wx = ca * world_c[:, 0] + sa * world_c[:, 1]
        wy = -sa * world_c[:, 0] + ca * world_c[:, 1]
        wz = world_c[:, 2]
        world_gnm = np.stack([wx, wy, wz], axis=-1).astype(np.float32)
        vis = _sigmoid(lm_raw[:, 3]).astype(np.float32)
        return lm_2d, world_gnm, vis, flag

    def track(self, rgb_u8: np.ndarray, mirror: bool = False) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        """Returns (lm_2d_norm [33, 2], lm_world_m [33, 3] Y-up right-handed, score)."""
        if mirror:
            rgb_u8 = np.ascontiguousarray(rgb_u8[:, ::-1])
        H, W = rgb_u8.shape[:2]
        self._last_img_wh = (W, H)

        # Scene-cut detection via tiny 32x32 thumbnail
        thumb = cv2.resize(rgb_u8, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        scene_cut = False
        if self._prev_thumb is not None:
            if float(np.mean(np.abs(thumb - self._prev_thumb))) > 22.0:
                scene_cut = True
        self._prev_thumb = thumb

        # Use temporal rotated ROI when locked
        if not scene_cut and self._roi_state is not None and self.last_score >= 0.60:
            cx, cy, roi_size, angle = self._roi_state
        else:
            cx, cy, roi_size, angle, _det_score = self.detect_roi(rgb_u8)
            if scene_cut:
                self.quat_filter.reset()
                self._roi_state = None
                self._last_good_roi = None

        lm_2d, world_gnm, vis, flag = self._run_lm_rotated(rgb_u8, cx, cy, roi_size, angle)

        # Multi-orientation acrobatic fallback when confidence drops (cartwheels, floor rolls, bridges)
        if flag < 0.62:
            best = (flag, lm_2d, world_gnm, vis)
            dcx, dcy, drsz, dang, _ = self.detect_roi(rgb_u8)
            ref = self._last_good_roi if self._last_good_roi is not None else (dcx, dcy, drsz, dang)
            rcx, rcy, rrsz, rang = ref
            cands = [(dcx, dcy, drsz, dang)]
            for da in (0.0, math.pi * 0.5, -math.pi * 0.5, math.pi):
                cands.append((rcx, rcy, min(max(W, H) * 1.25, rrsz * 1.18), self._wrap_angle(rang + da)))
            cands.append((dcx, dcy, min(max(W, H) * 1.25, drsz * 1.30), 0.0))
            for ccx, ccy, crsz, cang in cands:
                clm, cw, cvis, cflag = self._run_lm_rotated(rgb_u8, ccx, ccy, crsz, cang)
                if cflag > best[0]:
                    best = (cflag, clm, cw, cvis)
                if best[0] >= 0.85:
                    break
            flag, lm_2d, world_gnm, vis = best

        self.last_score = flag
        if flag < 0.35:
            self._roi_state = None
            return None, None, flag

        # Update smooth temporal rotated ROI for next frame
        next_roi = self._roi_from_landmarks(lm_2d, W, H)
        if next_roi is not None:
            if self._roi_state is None or scene_cut:
                self._roi_state = next_roi
            else:
                a_r = 0.45
                self._roi_state = (
                    (1.0 - a_r) * self._roi_state[0] + a_r * next_roi[0],
                    (1.0 - a_r) * self._roi_state[1] + a_r * next_roi[1],
                    (1.0 - a_r) * self._roi_state[2] + a_r * next_roi[2],
                    self._lerp_angle(self._roi_state[3], next_roi[3], 0.50),
                )
            self._last_good_roi = self._roi_state

        self.last_lm_2d = lm_2d
        self.last_lm_world = world_gnm
        self.last_vis = vis
        return lm_2d, world_gnm, flag

    def _refine_bone_dir(self, w: np.ndarray, idx_a: int, idx_b: int, blend_2d: float = 0.30) -> np.ndarray:
        """
        Compute 3D unit bone direction softly fused with sharper 2D image projection
        when the bone is not strongly foreshortened along Z.
        """
        v3 = w[idx_b] - w[idx_a]
        n3 = float(np.linalg.norm(v3))
        if n3 < 1e-5:
            return np.array([0.0, -1.0, 0.0], dtype=np.float32)
        u3 = v3 / n3
        if blend_2d <= 0.0 or self.last_lm_2d is None:
            return u3.astype(np.float32)

        W, H = self._last_img_wh
        aspect = float(W) / max(1.0, float(H))
        d2x = float(self.last_lm_2d[idx_b, 0] - self.last_lm_2d[idx_a, 0]) * aspect
        d2y = -float(self.last_lm_2d[idx_b, 1] - self.last_lm_2d[idx_a, 1])
        n2 = math.hypot(d2x, d2y)
        xy3 = math.hypot(float(u3[0]), float(u3[1]))
        # Only fuse XY when limb has clear 2D extent (not pointing straight at camera)
        if n2 < 0.025 or xy3 < 0.32:
            return u3.astype(np.float32)
        u2x, u2y = d2x / n2, d2y / n2
        # Project fused XY while keeping original Z magnitude
        w2 = blend_2d * _smoothstep(0.32, 0.72, xy3)
        fx = (1.0 - w2) * float(u3[0]) + w2 * (u2x * xy3)
        fy = (1.0 - w2) * float(u3[1]) + w2 * (u2y * xy3)
        out = np.array([fx, fy, float(u3[2])], dtype=np.float32)
        return (out / max(1e-6, float(np.linalg.norm(out)))).astype(np.float32)

    def retarget_to_gnm(
        self,
        engine: GNMBodyEngine,
        world_gnm: np.ndarray,
        vis: np.ndarray | None = None,
        smoothing: float = 0.25,
    ) -> np.ndarray:
        """
        Biomechanical hierarchical retargeting from BlazePose 33 3D world landmarks
        to GNM Body 64-joint world-aligned axis-angle rotations (64, 3):
          - Full-yaw pelvis & spine distribution (accurate 3/4 & side views)
          - 2-Bone analytical pole-plane IK on arms & legs (true 1-DoF anatomical knees & plane-aligned elbows)
          - Visibility-weighted anti-occlusion gating
          - Ground-leveled stance feet
          - Velocity-adaptive One-Euro filter in unit quaternion space (zero idle jitter, near-zero lag)
        """
        w = world_gnm
        jidx = engine.joint_idx
        R_world = [np.eye(3, dtype=np.float32) for _ in range(engine.num_joints)]
        R_local = [np.eye(3, dtype=np.float32) for _ in range(engine.num_joints)]
        rot_aa = np.zeros((engine.num_joints, 3), dtype=np.float32)

        def vis_w(idx: int) -> float:
            if vis is None:
                return 1.0
            return _smoothstep(0.06, 0.35, float(vis[idx]))

        def aim_joint_dir(
            jname: str,
            parent_jname: str,
            target_dir: np.ndarray,
            rest_key: tuple[str, str],
            max_deg: float = 172.0,
            weight: float = 1.0,
        ) -> None:
            ji = jidx[jname]
            pi = jidx[parent_jname]
            tn = float(np.linalg.norm(target_dir))
            if tn < 1e-4 or weight <= 1e-4:
                if self.prev_rot is not None:
                    R_local[ji] = axis_angle_to_rotmat(self.prev_rot[ji])
                    R_world[ji] = R_world[pi] @ R_local[ji]
                    rot_aa[ji] = self.prev_rot[ji]
                else:
                    R_world[ji] = R_world[pi]
                return
            t_dir = target_dir / tn
            rest_dir = engine.rest_dirs[rest_key]
            cur_dir = R_world[pi] @ rest_dir
            delta_world = shortest_arc_rotmat(cur_dir, t_dir)
            aa_delta = _clamp_vec_norm(rotmat_to_axis_angle(delta_world), math.radians(max_deg))
            new_Rw = axis_angle_to_rotmat(aa_delta) @ R_world[pi]
            new_Rl = R_world[pi].T @ new_Rw
            if weight < 0.999 and self.prev_rot is not None:
                R_prev_l = axis_angle_to_rotmat(self.prev_rot[ji])
                aa_diff = rotmat_to_axis_angle(R_prev_l.T @ new_Rl)
                R_local[ji] = R_prev_l @ axis_angle_to_rotmat(aa_diff * weight)
                R_world[ji] = R_world[pi] @ R_local[ji]
                rot_aa[ji] = rotmat_to_axis_angle(R_local[ji])
            else:
                R_world[ji] = new_Rw
                R_local[ji] = new_Rl
                rot_aa[ji] = rotmat_to_axis_angle(new_Rl)

        # 1. Unclamped Full-SO(3) Pelvis orientation (supports cartwheels, handstands, floor poses, 180 deg turns)
        hip_mid = 0.5 * (w[self.L_HIP] + w[self.R_HIP])
        sh_mid = 0.5 * (w[self.L_SHOULDER] + w[self.R_SHOULDER])
        up_vec = sh_mid - hip_mid
        up_n = float(np.linalg.norm(up_vec))
        if up_n > 1e-3:
            up_dir = up_vec / up_n
            if self.last_lm_2d is not None:
                W, H = self._last_img_wh
                aspect = float(W) / max(1.0, float(H))
                h2 = 0.5 * (self.last_lm_2d[self.L_HIP] + self.last_lm_2d[self.R_HIP])
                s2 = 0.5 * (self.last_lm_2d[self.L_SHOULDER] + self.last_lm_2d[self.R_SHOULDER])
                d2x = float(s2[0] - h2[0]) * aspect
                d2y = -float(s2[1] - h2[1])
                n2 = math.hypot(d2x, d2y)
                xy3 = math.hypot(float(up_dir[0]), float(up_dir[1]))
                if n2 > 0.015 and xy3 > 0.16:
                    w2 = 0.80 * _smoothstep(0.16, 0.45, xy3)
                    fx = (1.0 - w2) * float(up_dir[0]) + w2 * (d2x / n2 * xy3)
                    fy = (1.0 - w2) * float(up_dir[1]) + w2 * (d2y / n2 * xy3)
                    up_dir = np.array([fx, fy, float(up_dir[2])], dtype=np.float32)
                    up_dir /= max(1e-6, float(np.linalg.norm(up_dir)))
        else:
            up_dir = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        hip_left = w[self.L_HIP] - w[self.R_HIP]
        sh_left = w[self.L_SHOULDER] - w[self.R_SHOULDER]
        if float(np.linalg.norm(hip_left)) < 0.06 and float(np.linalg.norm(sh_left)) > 0.06:
            hip_left = sh_left
        if float(np.linalg.norm(hip_left)) > 1e-3:
            y_ax = up_dir
            x_raw = hip_left / float(np.linalg.norm(hip_left))
            z_ax = np.cross(x_raw, y_ax)
            z_n = float(np.linalg.norm(z_ax))
            if z_n > 1e-3:
                z_ax /= z_n
                x_ax = np.cross(y_ax, z_ax)
                x_ax /= max(1e-6, float(np.linalg.norm(x_ax)))
                R_world[0] = np.stack([x_ax, y_ax, z_ax], axis=1).astype(np.float32)
                R_local[0] = R_world[0]
                rot_aa[0] = rotmat_to_axis_angle(R_local[0])

        # 2. Biomechanical Spine C-Curl Flexion + Twist across spine_1..spine_3
        u_th_l = self._refine_bone_dir(w, self.L_HIP, self.L_KNEE, blend_2d=0.65)
        u_th_r = self._refine_bone_dir(w, self.R_HIP, self.R_KNEE, blend_2d=0.65)
        avg_th = 0.5 * (u_th_l + u_th_r)
        avg_th_n = float(np.linalg.norm(avg_th))
        curl_rad = 0.0
        if avg_th_n > 0.2:
            avg_th /= avg_th_n
            fold = float(np.dot(avg_th, R_world[0][:, 1]))
            if fold > 0.15 and float(np.dot(avg_th, R_world[0][:, 2])) > -0.25:
                curl_rad = math.radians(38.0) * _smoothstep(0.15, 0.85, fold)
        if curl_rad > 1e-3:
            R_world[0] = axis_angle_to_rotmat(R_world[0][:, 0] * (-curl_rad * 0.52)) @ R_world[0]
            R_local[0] = R_world[0]
            rot_aa[0] = rotmat_to_axis_angle(R_local[0])

        twist_sp = 0.0
        if float(np.linalg.norm(sh_left)) > 1e-3:
            sh_l = sh_left / float(np.linalg.norm(sh_left))
            y_sp = R_world[0][:, 1]
            cur_x = R_world[0][:, 0]
            twist_sp = _signed_twist_around_axis(cur_x, sh_l, y_sp)
            twist_sp = float(np.clip(twist_sp * 0.80, -math.radians(55.0), math.radians(55.0)))

        for sname, frac in (("spine_1", 0.30), ("spine_2", 0.35), ("spine_3", 0.35)):
            si = jidx[sname]
            pi = engine.joint_parents[si]
            Rp = R_world[pi]
            R_bend = axis_angle_to_rotmat(Rp[:, 0] * (curl_rad * frac))
            R_tw = axis_angle_to_rotmat(Rp[:, 1] * (twist_sp * frac))
            R_world[si] = R_tw @ R_bend @ Rp
            R_local[si] = Rp.T @ R_world[si]
            rot_aa[si] = rotmat_to_axis_angle(R_local[si])

        # 3. Neck & Head
        ear_mid = 0.5 * (w[self.L_EAR] + w[self.R_EAR])
        w_head = max(vis_w(self.L_EAR), vis_w(self.R_EAR))
        if w_head > 0.1:
            aim_joint_dir("neck", "spine_3", ear_mid - sh_mid, ("neck", "head"), max_deg=45.0, weight=0.55 * w_head)
            nose_vec = w[self.NOSE] - ear_mid
            ear_l = w[self.L_EAR] - w[self.R_EAR]
            if np.linalg.norm(nose_vec) > 1e-3 and np.linalg.norm(ear_l) > 1e-3:
                z_h = nose_vec / np.linalg.norm(nose_vec)
                x_h = ear_l / np.linalg.norm(ear_l)
                y_h = np.cross(z_h, x_h)
                if np.linalg.norm(y_h) > 1e-3:
                    y_h /= np.linalg.norm(y_h)
                    z_h = np.cross(x_h, y_h)
                    R_head_tgt = np.stack([x_h, y_h, z_h], axis=1).astype(np.float32)
                    hi = jidx["head"]
                    ni = jidx["neck"]
                    R_loc_h = R_world[ni].T @ R_head_tgt
                    aa_h = _clamp_vec_norm(rotmat_to_axis_angle(R_loc_h) * w_head, math.radians(55.0))
                    R_local[hi] = axis_angle_to_rotmat(aa_h)
                    R_world[hi] = R_world[ni] @ R_local[hi]
                    rot_aa[hi] = aa_h

        # 4. Arms (L/R): clavicle lift + 2-bone pole-plane twist alignment for anatomical elbow flexion
        for side, s_sh, s_el, s_wr, s_idx in (
            ("left", self.L_SHOULDER, self.L_ELBOW, self.L_WRIST, self.L_INDEX),
            ("right", self.R_SHOULDER, self.R_ELBOW, self.R_WRIST, self.R_INDEX),
        ):
            sh_name = f"{side}_shoulder"
            arm_name = f"{side}_arm"
            el_name = f"{side}_elbow"
            ha_name = f"{side}_hand"
            shi, ai, ei = jidx[sh_name], jidx[arm_name], jidx[el_name]
            sp3i = jidx["spine_3"]
            R_world[shi] = R_world[sp3i]

            w_up = min(vis_w(s_sh), vis_w(s_el))
            w_fo = min(vis_w(s_el), vis_w(s_wr))
            u_up = self._refine_bone_dir(w, s_sh, s_el, blend_2d=0.65)
            u_fo = self._refine_bone_dir(w, s_el, s_wr, blend_2d=0.65)

            torso_up = R_world[sp3i][:, 1]
            elev = max(0.0, float(np.dot(u_up, torso_up)) + 0.40)
            sgn = 1.0 if side == "left" else -1.0
            aa_clav = np.array([0.0, 0.0, sgn * min(0.48, elev * 0.30) * max(0.3, w_up)], dtype=np.float32)
            R_local[shi] = axis_angle_to_rotmat(aa_clav)
            R_world[shi] = R_world[sp3i] @ R_local[shi]
            rot_aa[shi] = aa_clav

            aim_joint_dir(arm_name, sh_name, u_up, (arm_name, el_name), max_deg=175.0, weight=max(0.25, w_up))

            if w_fo > 0.12:
                bend_rad = math.acos(float(np.clip(np.dot(u_up, u_fo), -1.0, 1.0)))
                bend_w = _smoothstep(math.radians(10.0), math.radians(24.0), bend_rad) * w_fo
                if bend_w > 1e-3:
                    n_plane = np.cross(u_up, u_fo)
                    n_norm = float(np.linalg.norm(n_plane))
                    if n_norm > 1e-4:
                        n_plane = (n_plane / n_norm).astype(np.float32)
                        # Verified directly from gnm_body.npz: +col1 flexes forward for BOTH left & right elbows
                        hinge_rest = engine.bone_orientations[ei, :, 1]
                        cur_hinge = R_world[ai] @ hinge_rest
                        twist_rad = _signed_twist_around_axis(cur_hinge, n_plane, u_up)
                        twist_rad = float(np.clip(twist_rad * bend_w, -math.radians(165.0), math.radians(165.0)))
                        R_tw = axis_angle_to_rotmat(u_up * twist_rad)
                        R_world[ai] = R_tw @ R_world[ai]
                        R_local[ai] = R_world[shi].T @ R_world[ai]
                        rot_aa[ai] = rotmat_to_axis_angle(R_local[ai])

            # Anatomical 1-DoF elbow hinge + compliant residual (prevents backwards elbow hyperextension)
            hinge_world = R_world[ai] @ engine.bone_orientations[ei, :, 1]
            cur_fo = R_world[ai] @ engine.rest_dirs[(el_name, ha_name)]
            flex_rad = _signed_twist_around_axis(cur_fo, u_fo, hinge_world)
            flex_clamped = float(np.clip(flex_rad, 0.0, math.radians(150.0)))
            R_hinge_w = axis_angle_to_rotmat(hinge_world * flex_clamped) @ R_world[ai]
            hinged_fo = R_hinge_w @ engine.rest_dirs[(el_name, ha_name)]
            aa_res = _clamp_vec_norm(rotmat_to_axis_angle(shortest_arc_rotmat(hinged_fo, u_fo)) * 0.65, math.radians(35.0))
            R_world[ei] = axis_angle_to_rotmat(aa_res) @ R_hinge_w
            R_local[ei] = R_world[ai].T @ R_world[ei]
            rot_aa[ei] = rotmat_to_axis_angle(R_local[ei])
            w_ha = min(vis_w(s_wr), vis_w(s_idx))
            if w_ha > 0.15:
                u_ha = self._refine_bone_dir(w, s_wr, s_idx, blend_2d=0.50)
                aim_joint_dir(ha_name, el_name, u_ha, (el_name, ha_name), max_deg=65.0, weight=0.55 * w_ha)

        # 5. Legs (L/R): 2-bone pole-plane IK + unclamped femur roll + compliant anatomical knee hinge
        min_ankle_y = min(float(w[self.L_ANKLE, 1]), float(w[self.R_ANKLE, 1]))
        for side, s_hip, s_kn, s_an, s_toe in (
            ("left", self.L_HIP, self.L_KNEE, self.L_ANKLE, self.L_FOOT_IDX),
            ("right", self.R_HIP, self.R_KNEE, self.R_ANKLE, self.R_FOOT_IDX),
        ):
            leg_name = f"{side}_leg"
            kn_name = f"{side}_knee"
            ft_name = f"{side}_foot"
            tb_name = f"{side}_toe_base"
            li, ki = jidx[leg_name], jidx[kn_name]

            w_th = min(vis_w(s_hip), vis_w(s_kn))
            w_sh = min(vis_w(s_kn), vis_w(s_an))
            u_th = self._refine_bone_dir(w, s_hip, s_kn, blend_2d=0.65)
            u_sh = self._refine_bone_dir(w, s_kn, s_an, blend_2d=0.65)

            aim_joint_dir(leg_name, "hips", u_th, (leg_name, kn_name), max_deg=170.0, weight=max(0.25, w_th))
            if w_sh > 0.12:
                k_rad = math.acos(float(np.clip(np.dot(u_th, u_sh), -1.0, 1.0)))
                k_w = _smoothstep(math.radians(8.0), math.radians(20.0), k_rad) * w_sh
                if k_w > 1e-3:
                    n_knee = np.cross(u_th, u_sh)
                    nn = float(np.linalg.norm(n_knee))
                    if nn > 1e-4:
                        n_knee = (n_knee / nn).astype(np.float32)
                        hinge_rest = engine.bone_orientations[ki, :, 1]
                        cur_hinge = R_world[li] @ hinge_rest
                        tw_leg = _signed_twist_around_axis(cur_hinge, n_knee, u_th)
                        tw_leg = float(np.clip(tw_leg * k_w, -math.radians(175.0), math.radians(175.0)))
                        R_tw = axis_angle_to_rotmat(u_th * tw_leg)
                        R_world[li] = R_tw @ R_world[li]
                        R_local[li] = R_world[0].T @ R_world[li]
                        rot_aa[li] = rotmat_to_axis_angle(R_local[li])

            hinge_world = R_world[li] @ engine.bone_orientations[ki, :, 1]
            cur_shin = R_world[li] @ engine.rest_dirs[(kn_name, ft_name)]
            flex_rad = _signed_twist_around_axis(cur_shin, u_sh, hinge_world)
            flex_clamped = float(np.clip(flex_rad, 0.0, math.radians(156.0)))
            R_hinge_w = axis_angle_to_rotmat(hinge_world * flex_clamped) @ R_world[li]
            hinged_shin = R_hinge_w @ engine.rest_dirs[(kn_name, ft_name)]
            aa_res = _clamp_vec_norm(rotmat_to_axis_angle(shortest_arc_rotmat(hinged_shin, u_sh)) * 0.72, math.radians(45.0))
            R_world[ki] = axis_angle_to_rotmat(aa_res) @ R_hinge_w
            R_local[ki] = R_world[li].T @ R_world[ki]
            rot_aa[ki] = rotmat_to_axis_angle(R_local[ki])

            w_ft = min(vis_w(s_an), vis_w(s_toe))
            if w_ft > 0.15:
                u_ft = w[s_toe] - w[s_an]
                if float(np.linalg.norm(u_ft)) > 1e-4:
                    u_ft = u_ft / float(np.linalg.norm(u_ft))
                    # Level stance foot smoothly toward horizontal ground plane when close to floor
                    is_stance = _smoothstep(0.11, 0.03, float(w[s_an, 1]) - min_ankle_y)
                    if is_stance > 0.05:
                        u_flat = np.array([u_ft[0], -0.10, u_ft[2]], dtype=np.float32)
                        if float(np.linalg.norm(u_flat)) > 1e-4:
                            u_flat /= float(np.linalg.norm(u_flat))
                            u_ft = (1.0 - 0.65 * is_stance) * u_ft + (0.65 * is_stance) * u_flat
                    aim_joint_dir(ft_name, kn_name, u_ft, (ft_name, tb_name), max_deg=55.0, weight=0.70 * w_ft)

        # 6. Velocity-adaptive One-Euro filter in unit quaternion space (zero idle jitter, near-zero lag)
        rot_filtered = self.quat_filter.filter(rot_aa, smoothing=smoothing)
        self.prev_rot = rot_filtered.copy()
        return rot_filtered


# ==============================================================================
# NLF-L / NLF-S 3D SMPL (NeurIPS 2024, isarandi/nlf) -> GNM Body v4 Retargeter
# Runs natively inside TouchDesigner 2025+'s bundled PyTorch CUDA (RTX GPU)
# ==============================================================================

SMPL24_PARENTS = [
    -1,  # 0 pelvis
     0,  # 1 left_hip
     0,  # 2 right_hip
     0,  # 3 spine1
     1,  # 4 left_knee
     2,  # 5 right_knee
     3,  # 6 spine2
     4,  # 7 left_ankle
     5,  # 8 right_ankle
     6,  # 9 spine3
     7,  # 10 left_foot
     8,  # 11 right_foot
     9,  # 12 neck
     9,  # 13 left_collar
     9,  # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
    20,  # 22 left_hand
    21,  # 23 right_hand
]

GNM_TO_SMPL24 = {
    "hips": 0,
    "left_leg": 1,
    "right_leg": 2,
    "spine_1": 3,
    "left_knee": 4,
    "right_knee": 5,
    "spine_2": 6,
    "left_foot": 7,
    "right_foot": 8,
    "spine_3": 9,
    "left_toe_base": 10,
    "right_toe_base": 11,
    "neck": 12,
    "left_shoulder": 13,
    "right_shoulder": 14,
    "head": 15,
    "left_arm": 16,
    "right_arm": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_hand": 20,
    "right_hand": 21,
}

# Proper 180-deg X-axis rotation converting NLF camera (X-right, Y-down, Z-away)
# -> GNM / OpenGL / TouchDesigner camera (X-right, Y-up, Z-toward)
_NLF_TO_GNM_CAM = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

_NLF_ALIGN_PAIRS = [
    ("hips", 0, 2.5), ("spine_1", 3, 1.5), ("spine_3", 9, 2.0), ("neck", 12, 1.8), ("head", 15, 1.8),
    ("left_arm", 16, 1.8), ("right_arm", 17, 1.8), ("left_elbow", 18, 1.4), ("right_elbow", 19, 1.4),
    ("left_hand", 20, 1.1), ("right_hand", 21, 1.1),
    ("left_leg", 1, 2.0), ("right_leg", 2, 2.0), ("left_knee", 4, 1.5), ("right_knee", 5, 1.5),
    ("left_foot", 7, 1.3), ("right_foot", 8, 1.3),
]


def _slerp_aa_step(rot_curr: np.ndarray, rot_tgt: np.ndarray, alpha: float) -> np.ndarray:
    """Fast shortest-hemisphere quaternion NLERP step between two (64, 3) axis-angle arrays."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a >= 0.999:
        return rot_tgt.copy()
    if a <= 1e-4:
        return rot_curr.copy()
    q0 = axis_angle_to_quat(rot_curr)
    q1 = axis_angle_to_quat(rot_tgt)
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dots < 0.0, -q1, q1)
    q = (1.0 - a) * q0 + a * q1
    q /= np.maximum(1e-8, np.linalg.norm(q, axis=-1, keepdims=True))
    return quat_to_axis_angle(q)


def build_gnm_to_smpl_rest_offsets(engine: GNMBodyEngine) -> dict[str, np.ndarray]:
    """Constant rest-pose rotations Q_j mapping GNM Body A-pose rest limbs -> SMPL T-pose."""
    Q = {name: np.eye(3, dtype=np.float32) for name in engine.joint_names}
    j = engine.template_joints
    ji = engine.joint_idx

    def rdir(a: str, b: str) -> np.ndarray:
        v = j[ji[b]] - j[ji[a]]
        return (v / max(1e-7, float(np.linalg.norm(v)))).astype(np.float32)

    Q_larm = shortest_arc_rotmat(rdir("left_arm", "left_elbow"), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    Q_rarm = shortest_arc_rotmat(rdir("right_arm", "right_elbow"), np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    Q_lel = shortest_arc_rotmat(rdir("left_elbow", "left_hand"), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    Q_rel = shortest_arc_rotmat(rdir("right_elbow", "right_hand"), np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    Q_lleg = shortest_arc_rotmat(rdir("left_leg", "left_knee"), np.array([0.0, -1.0, 0.0], dtype=np.float32))
    Q_rleg = shortest_arc_rotmat(rdir("right_leg", "right_knee"), np.array([0.0, -1.0, 0.0], dtype=np.float32))
    Q_lkn = shortest_arc_rotmat(rdir("left_knee", "left_foot"), np.array([0.0, -1.0, 0.0], dtype=np.float32))
    Q_rkn = shortest_arc_rotmat(rdir("right_knee", "right_foot"), np.array([0.0, -1.0, 0.0], dtype=np.float32))

    Q["left_arm"] = Q_larm
    Q["right_arm"] = Q_rarm
    Q["left_elbow"] = Q_lel
    Q["right_elbow"] = Q_rel
    Q["left_hand"] = Q_lel
    Q["right_hand"] = Q_rel
    Q["left_leg"] = Q_lleg
    Q["right_leg"] = Q_rleg
    Q["left_knee"] = Q_lkn
    Q["right_knee"] = Q_rkn
    return Q


def retarget_smpl24_to_gnm64(
    pose_72: np.ndarray,
    engine: GNMBodyEngine,
    q_rest: dict[str, np.ndarray],
) -> np.ndarray:
    """
    Exact world-space conjugate retargeting:
        R_gnm_world[j] = C @ R_smpl_world[s] @ Q_j
        R_gnm_local[j] = R_gnm_world[parent(j)].T @ R_gnm_world[j]
    Zero singularities, zero 180-deg flips, exact SMPL twist & spine C-curl.
    """
    aa = pose_72.reshape(24, 3).astype(np.float32)
    R_smpl_loc = axis_angle_to_rotmat(aa)
    R_smpl_w = np.zeros((24, 3, 3), dtype=np.float32)
    R_smpl_w[0] = R_smpl_loc[0]
    for i in range(1, 24):
        R_smpl_w[i] = R_smpl_w[SMPL24_PARENTS[i]] @ R_smpl_loc[i]

    rot_out = np.zeros((engine.num_joints, 3), dtype=np.float32)
    R_gnm_w: list[np.ndarray] = [np.eye(3, dtype=np.float32)] * engine.num_joints

    for ji, jname in enumerate(engine.joint_names):
        pi = engine.joint_parents[ji]
        if jname in GNM_TO_SMPL24:
            si = GNM_TO_SMPL24[jname]
            Rw = _NLF_TO_GNM_CAM @ R_smpl_w[si] @ q_rest[jname]
        else:
            Rw = R_gnm_w[pi] if pi >= 0 else np.eye(3, dtype=np.float32)
        R_gnm_w[ji] = Rw
        R_loc = Rw if pi < 0 else (R_gnm_w[pi].T @ Rw)
        rot_out[ji] = rotmat_to_axis_angle(R_loc)
    return rot_out


def solve_cam_t_from_nlf_joints(
    gnm_world_joints: np.ndarray,
    nlf_joints3d_mm: np.ndarray,
    nlf_joints2d_px: np.ndarray,
    joint_idx: dict[str, int],
    W: int,
    H: int,
    fov_y_deg: float = 52.0,
) -> np.ndarray:
    """
    Align GNM Body 3D joints to NLF metric camera-space 3D joints + fine 2D perspective fit.
    Returns cam_t = [tx, ty, tz] where world_offset = (tx, ty, -tz) for a camera at (0,0,0) looking -Z.
    """
    j3_m = (nlf_joints3d_mm / 1000.0).astype(np.float64)
    j3_gnm = np.stack([j3_m[:, 0], -j3_m[:, 1], -j3_m[:, 2]], axis=-1)

    P = np.array([gnm_world_joints[joint_idx[gn]] for gn, _, _ in _NLF_ALIGN_PAIRS], dtype=np.float64)
    Q3 = np.array([j3_gnm[si] for _, si, _ in _NLF_ALIGN_PAIRS], dtype=np.float64)
    U2 = np.array([nlf_joints2d_px[si] for _, si, _ in _NLF_ALIGN_PAIRS], dtype=np.float64)
    wts = np.array([w for _, _, w in _NLF_ALIGN_PAIRS], dtype=np.float64)

    sw = wts[:, None]
    delta3 = (sw * (Q3 - P)).sum(axis=0) / float(wts.sum())
    tx = float(delta3[0])
    ty = float(delta3[1])
    tz = float(np.clip(-delta3[2], 1.2, 12.0))
    tz_prior = tz

    fy = (0.5 * H) / math.tan(math.radians(fov_y_deg * 0.5))
    cx, cy = 0.5 * W, 0.5 * H
    sw_s = np.sqrt(wts)
    for _ in range(4):
        depth = np.maximum(0.4, tz - P[:, 2])
        inv_d = 1.0 / depth
        ru = (cx + fy * (P[:, 0] + tx) * inv_d) - U2[:, 0]
        rv = (cy - fy * (P[:, 1] + ty) * inv_d) - U2[:, 1]
        J = np.zeros((2 * len(P), 3), dtype=np.float64)
        r = np.zeros(2 * len(P), dtype=np.float64)
        J[0::2, 0] = (fy * inv_d) * sw_s
        J[0::2, 2] = (-fy * (P[:, 0] + tx) * (inv_d * inv_d)) * sw_s
        J[1::2, 1] = (-fy * inv_d) * sw_s
        J[1::2, 2] = (fy * (P[:, 1] + ty) * (inv_d * inv_d)) * sw_s
        r[0::2] = ru * sw_s
        r[1::2] = rv * sw_s
        H_m = J.T @ J + 1e-3 * np.eye(3)
        g_v = J.T @ r
        H_m[2, 2] += 15000.0
        g_v[2] += 15000.0 * (tz - tz_prior)
        step = np.linalg.solve(H_m, -g_v)
        tx += float(step[0])
        ty += float(step[1])
        tz = float(np.clip(tz + step[2], 1.2, 12.0))

    return np.array([tx, ty, tz], dtype=np.float32)


class NLFSMPLTracker:
    """
    Native PyTorch CUDA Neural Localizer Fields (NLF-L / NLF-S) 3D SMPL tracker for TouchDesigner 2025+.
    Supports:
      1. Async Realtime mode (60 FPS TD main thread + background CUDA thread + SLERP interpolation)
      2. Frame-Locked sync mode (0-lag exact pose per video frame)
      3. Batch Video Pre-Cache (.nlf_cache.npz) for instant 60 FPS 0-lag playback & scrubbing
    """

    MODEL_FILES = {
        "nlf_l": "nlf_l_multi_0.3.2.torchscript",
        "nlf_s": "nlf_s_multi_0.2.2.torchscript",
    }

    def __init__(self, weights_dir: str | Path, variant: str = "nlf_l", engine: GNMBodyEngine | None = None):
        import site
        import sys
        # Ensure we load PyTorch built for the CURRENT Python ABI (e.g. Python 3.11 inside TD 2025),
        # never a mismatched Python 3.12/3.13 site-packages injected via TD Preferences/PYTHONPATH!
        ver_tag = f"python{sys.version_info.major}{sys.version_info.minor}"
        candidate_sps = [
            os.path.join(sys.prefix, "Lib", "site-packages"),
            site.getusersitepackages(),
            os.path.join(os.environ.get("APPDATA", ""), "Python", f"Python{sys.version_info.major}{sys.version_info.minor}", "site-packages"),
        ]
        # Insert valid ABI-matched site-packages (preferring ones that contain torch) at the front
        valid_sps = []
        for sp in candidate_sps:
            if sp and os.path.isdir(sp) and sp not in valid_sps:
                valid_sps.append(sp)
        # Prioritize any candidate that actually contains torch
        valid_sps.sort(key=lambda p: 0 if os.path.isdir(os.path.join(p, "torch")) else 1)
        for sp in reversed(valid_sps):
            if sp in sys.path:
                sys.path.remove(sp)
            sys.path.insert(0, sp)
            torch_lib = os.path.join(sp, "torch", "lib")
            if os.path.isdir(torch_lib) and hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(torch_lib)
                except Exception:
                    pass
        # Demote foreign Python version site-packages below ABI-matched paths
        foreign = [p for p in list(sys.path) if ("site-packages" in p.lower() and "python3" in p.lower() and ver_tag not in p.lower())]
        for fp in foreign:
            sys.path.remove(fp)
            sys.path.append(fp)
        # Clear ANY half-loaded broken torch/torchvision submodules from earlier failed import
        if "torch" not in sys.modules or not hasattr(sys.modules["torch"], "cuda"):
            for k in [m for m in list(sys.modules) if m == "torch" or m.startswith("torch.") or m == "torchvision" or m.startswith("torchvision.")]:
                del sys.modules[k]

        import torch
        import torchvision  # required for NLF TorchScript custom ops

        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is not available on this GPU")

        self.weights_dir = Path(weights_dir)
        self.variant = variant if variant in self.MODEL_FILES else "nlf_l"
        model_path = self.weights_dir / self.MODEL_FILES[self.variant]
        if not model_path.exists():
            # Fallback to the other variant if present
            alt = "nlf_s" if self.variant == "nlf_l" else "nlf_l"
            alt_path = self.weights_dir / self.MODEL_FILES[alt]
            if alt_path.exists():
                self.variant = alt
                model_path = alt_path
            else:
                raise FileNotFoundError(f"NLF TorchScript checkpoint not found: {model_path}")

        self.model_path = model_path
        self.device_name = torch.cuda.get_device_name(0)
        self.model = torch.jit.load(str(model_path)).cuda().eval()
        self.has_estimate = hasattr(self.model, "estimate_smpl_batched")
        self.q_rest = build_gnm_to_smpl_rest_offsets(engine) if engine is not None else None

        # Temporal state
        self._last_box: np.ndarray | None = None  # [x, y, w, h]
        self._det_counter = 0
        self._prev_thumb: np.ndarray | None = None
        self.quat_filter = QuatOneEuroFilter(num_joints=64, fps=30.0)
        self.last_rot = np.zeros((64, 3), dtype=np.float32)
        self.last_cam_t = np.array([0.0, 0.0, 4.2], dtype=np.float32)
        self.last_score = 0.0
        self.last_ms = 0.0

        # Async worker thread state (non-blocking 60 FPS TD!)
        self._lock = threading.Lock()
        self._evt = threading.Event()
        self._stop = False
        self._pending: tuple[np.ndarray, float, bool] | None = None
        self._target_rot: np.ndarray | None = None
        self._target_cam_t: np.ndarray | None = None
        self._target_score: float = 0.0
        self._target_ms: float = 0.0
        self._target_seq: int = 0
        self._async_engine: GNMBodyEngine | None = engine
        self._worker: threading.Thread | None = None

        # Video cache state
        self._cache_path: str | None = None
        self._cache_data: dict[str, np.ndarray] | None = None
        self.bake_running: bool = False
        self.bake_status: str = ""
        self._bake_thread: threading.Thread | None = None

    def close(self) -> None:
        self._stop = True
        self._evt.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self._worker = None
        try:
            del self.model
            self._torch.cuda.empty_cache()
        except Exception:
            pass

    def reset_temporal(self) -> None:
        self._last_box = None
        self._det_counter = 0
        self._prev_thumb = None
        self.quat_filter.reset()

    def _infer_single(self, rgb_u8: np.ndarray, engine: GNMBodyEngine, fov_y_deg: float = 52.0, mirror: bool = False):
        """Run single-frame NLF-L/S CUDA inference -> (rot_64x3, cam_t_3, score, ms)."""
        torch = self._torch
        if mirror:
            rgb_u8 = np.ascontiguousarray(rgb_u8[:, ::-1])
        H, W = rgb_u8.shape[:2]

        # Downscale very large frames to max side 960px for fast GPU transfer without losing accuracy
        scale = 1.0
        if max(H, W) > 960:
            scale = 960.0 / float(max(H, W))
            rgb_in = cv2.resize(rgb_u8, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
        else:
            rgb_in = rgb_u8
        Hi, Wi = rgb_in.shape[:2]

        # Scene cut check
        thumb = cv2.resize(rgb_in, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        scene_cut = False
        if self._prev_thumb is not None and float(np.mean(np.abs(thumb - self._prev_thumb))) > 22.0:
            scene_cut = True
            self._last_box = None
            self.quat_filter.reset()
        self._prev_thumb = thumb

        t0 = time.perf_counter()
        t_img = torch.from_numpy(np.ascontiguousarray(rgb_in)).permute(2, 0, 1).unsqueeze(0).cuda(non_blocking=True)

        use_temporal = (
            self.has_estimate
            and self._last_box is not None
            and not scene_cut
            and (self._det_counter % 24) != 0
        )

        pred = {}
        with torch.inference_mode(), torch.device("cuda"):
            if use_temporal:
                b_t = torch.from_numpy(self._last_box[None, :4].astype(np.float32)).cuda()
                pred = self.model.estimate_smpl_batched(
                    t_img, [b_t], default_fov_degrees=float(fov_y_deg), num_aug=1, model_name="smpl"
                )
            else:
                pred = self.model.detect_smpl_batched(
                    t_img, default_fov_degrees=float(fov_y_deg), num_aug=1,
                    detector_threshold=0.20, suppress_implausible_poses=False,
                )
                # If full detector missed a coiled pose, retry once with previous temporal box!
                if ("pose" not in pred or len(pred["pose"][0]) == 0) and self.has_estimate and self._last_box is not None:
                    b_t = torch.from_numpy(self._last_box[None, :4].astype(np.float32)).cuda()
                    pred = self.model.estimate_smpl_batched(
                        t_img, [b_t], default_fov_degrees=float(fov_y_deg), num_aug=1, model_name="smpl"
                    )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        self._det_counter += 1

        if "pose" not in pred or len(pred["pose"][0]) == 0:
            return None, None, 0.0, ms

        # Pick largest / highest-confidence person
        pick = 0
        if "boxes" in pred and len(pred["boxes"][0]) > 1:
            bs = pred["boxes"][0].cpu().numpy()
            if bs.shape[1] >= 5:
                pick = int(np.argmax(bs[:, 4] * np.sqrt(np.maximum(1.0, bs[:, 2] * bs[:, 3]))))

        pose_72 = pred["pose"][0][pick].cpu().numpy()
        j3_mm = pred["joints3d"][0][pick].cpu().numpy()
        j2_px = pred["joints2d"][0][pick].cpu().numpy()
        score = 0.95
        if "boxes" in pred and pred["boxes"][0].shape[1] >= 5:
            score = float(pred["boxes"][0][pick, 4].item())

        # Update smooth temporal bounding box from predicted 2D joints (tight + 28% padding)
        x0, x1 = float(j2_px[:, 0].min()), float(j2_px[:, 0].max())
        y0, y1 = float(j2_px[:, 1].min()), float(j2_px[:, 1].max())
        bw, bh = max(60.0, x1 - x0), max(60.0, y1 - y0)
        pad_x, pad_y = bw * 0.28, bh * 0.24
        nb = np.array([
            max(0.0, x0 - pad_x),
            max(0.0, y0 - pad_y),
            min(float(Wi), x1 + pad_x) - max(0.0, x0 - pad_x),
            min(float(Hi), y1 + pad_y) - max(0.0, y0 - pad_y),
        ], dtype=np.float32)
        if self._last_box is None or scene_cut:
            self._last_box = nb
        else:
            self._last_box = 0.35 * self._last_box + 0.65 * nb

        if self.q_rest is None:
            self.q_rest = build_gnm_to_smpl_rest_offsets(engine)

        rot = retarget_smpl24_to_gnm64(pose_72, engine, self.q_rest)
        # Compute metric + perspective camera-space translation using GNM world joints
        # (lightweight local FK copy so worker thread never mutates engine.world_joints!)
        j_world = self._quick_fk(engine, rot)
        cam_t = solve_cam_t_from_nlf_joints(j_world, j3_mm, j2_px, engine.joint_idx, Wi, Hi, fov_y_deg=fov_y_deg)
        return rot, cam_t, score, ms

    @staticmethod
    def _quick_fk(engine: GNMBodyEngine, rot_aa: np.ndarray) -> np.ndarray:
        R_loc = axis_angle_to_rotmat(rot_aa)
        j_bind = engine.bind_joints
        T_R = np.zeros((engine.num_joints, 3, 3), dtype=np.float32)
        T_t = np.zeros((engine.num_joints, 3), dtype=np.float32)
        T_R[0] = R_loc[0]
        T_t[0] = j_bind[0]
        for ji in range(1, engine.num_joints):
            pi = engine.joint_parents[ji]
            T_R[ji] = T_R[pi] @ R_loc[ji]
            T_t[ji] = T_R[pi] @ (j_bind[ji] - j_bind[pi]) + T_t[pi]
        return T_t

    def track_sync(
        self,
        rgb_u8: np.ndarray,
        engine: GNMBodyEngine,
        fov_y_deg: float = 52.0,
        mirror: bool = False,
        smoothing: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        rot, cam_t, score, ms = self._infer_single(rgb_u8, engine, fov_y_deg=fov_y_deg, mirror=mirror)
        self.last_ms = ms
        self.last_score = score
        if rot is not None:
            rot_f = self.quat_filter.filter(rot, smoothing=smoothing)
            self.last_rot = rot_f
            a_t = max(0.25, 1.0 - smoothing * 0.7)
            self.last_cam_t = (1.0 - a_t) * self.last_cam_t + a_t * cam_t
        return self.last_rot.copy(), self.last_cam_t.copy(), self.last_score, self.last_ms

    # ---- Async Realtime 60 FPS Background CUDA Worker ----
    def _ensure_worker(self, engine: GNMBodyEngine) -> None:
        self._async_engine = engine
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop = False
        self._worker = threading.Thread(target=self._worker_loop, name=f"NLF_{self.variant}_CUDA", daemon=True)
        self._worker.start()

    def _worker_loop(self) -> None:
        while not self._stop:
            self._evt.wait(timeout=0.1)
            self._evt.clear()
            if self._stop:
                break
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None or self._async_engine is None:
                continue
            rgb_u8, fov_y_deg, mirror = job
            try:
                rot, cam_t, score, ms = self._infer_single(rgb_u8, self._async_engine, fov_y_deg=fov_y_deg, mirror=mirror)
                with self._lock:
                    self._target_ms = ms
                    self._target_score = score
                    if rot is not None:
                        self._target_rot = rot
                        self._target_cam_t = cam_t
                        self._target_seq += 1
            except Exception as e:
                print(f"[NLF Worker] error: {e}")

    def step_async(
        self,
        rgb_u8: np.ndarray | None,
        engine: GNMBodyEngine,
        fov_y_deg: float = 52.0,
        mirror: bool = False,
        smoothing: float = 0.22,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Non-blocking 60 FPS step: submits latest RGB frame if worker is idle, smoothly SLERPs to latest 3D pose."""
        self._ensure_worker(engine)
        if rgb_u8 is not None:
            with self._lock:
                # Overwrite 1-slot pending frame (never queues backlog -> minimum latency!)
                self._pending = (rgb_u8, float(fov_y_deg), bool(mirror))
            self._evt.set()

        with self._lock:
            t_rot = self._target_rot
            t_cam = self._target_cam_t
            self.last_score = self._target_score
            self.last_ms = self._target_ms

        if t_rot is not None:
            # Smooth 60 FPS quaternion glide toward latest NLF pose (~220-400 ms/s responsive follow)
            s = float(np.clip(smoothing, 0.0, 0.92))
            alpha = float(np.clip(0.55 * (1.0 - 0.72 * s), 0.08, 0.65))
            self.last_rot = _slerp_aa_step(self.last_rot, t_rot, alpha)
            self.last_cam_t = (1.0 - alpha) * self.last_cam_t + alpha * t_cam
        return self.last_rot.copy(), self.last_cam_t.copy(), self.last_score, self.last_ms

    # ---- Video Batch Pre-Cache (.nlf_cache.npz) ----
    def cache_file_for(self, media_path: str | Path) -> Path:
        mp = Path(media_path)
        sidecar = mp.with_suffix(".nlf_cache.npz")
        if sidecar.exists():
            return sidecar
        cdir = self.weights_dir / "video_caches"
        cdir.mkdir(parents=True, exist_ok=True)
        return cdir / f"{mp.stem}.nlf_cache.npz"

    def get_cached_frame(self, media_path: str | Path, frame_idx: int) -> tuple[np.ndarray, np.ndarray, float] | None:
        mp = str(media_path)
        if self._cache_path != mp:
            self._cache_path = mp
            self._cache_data = None
            cp = self.cache_file_for(mp)
            if cp.exists():
                try:
                    d = np.load(str(cp))
                    self._cache_data = {
                        "rot_all": d["rot_all"].astype(np.float32),
                        "cam_t_all": d["cam_t_all"].astype(np.float32),
                        "scores": d["scores"].astype(np.float32) if "scores" in d else np.ones(len(d["rot_all"]), dtype=np.float32),
                    }
                    print(f"[NLF Cache] Loaded {len(self._cache_data['rot_all'])} baked frames from {cp.name}")
                except Exception as e:
                    print(f"[NLF Cache] Failed to load {cp}: {e}")
        if self._cache_data is None:
            return None
        n = len(self._cache_data["rot_all"])
        if n <= 0:
            return None
        k = max(0, min(n - 1, int(frame_idx)))
        return self._cache_data["rot_all"][k].copy(), self._cache_data["cam_t_all"][k].copy(), float(self._cache_data["scores"][k])

    def start_bake_video_cache(self, media_path: str | Path, engine: GNMBodyEngine, fov_y_deg: float = 52.0) -> str:
        """Start background batched (B=8) NLF analysis of a video file -> saves .nlf_cache.npz for 0-lag 60 FPS playback."""
        if self.bake_running:
            return self.bake_status
        mp = Path(media_path)
        if not mp.exists():
            self.bake_status = f"FILE NOT FOUND: {mp.name}"
            return self.bake_status
        self.bake_running = True
        self.bake_status = f"BAKING {mp.name}..."
        self._bake_thread = threading.Thread(
            target=self._bake_worker, args=(mp, engine, float(fov_y_deg)), name="NLF_Bake_Video", daemon=True
        )
        self._bake_thread.start()
        return self.bake_status

    def _bake_worker(self, mp: Path, engine: GNMBodyEngine, fov_y_deg: float) -> None:
        torch = self._torch
        try:
            cap = cv2.VideoCapture(str(mp))
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if N <= 0:
                self.bake_status = "BAKE ERROR: 0 FRAMES"
                self.bake_running = False
                return

            if self.q_rest is None:
                self.q_rest = build_gnm_to_smpl_rest_offsets(engine)

            rot_all = np.zeros((N, engine.num_joints, 3), dtype=np.float32)
            cam_t_all = np.zeros((N, 3), dtype=np.float32)
            scores = np.zeros(N, dtype=np.float32)
            valid = np.zeros(N, dtype=bool)
            last_box = None

            BATCH = 8
            buf = []
            idxs = []
            fi = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if max(H, W) > 960:
                    sc = 960.0 / float(max(H, W))
                    rgb = cv2.resize(rgb, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA)
                buf.append(rgb)
                idxs.append(fi)
                fi += 1
                if len(buf) == BATCH or fi == N:
                    Hi, Wi = buf[0].shape[:2]
                    t_b = torch.from_numpy(np.stack(buf, axis=0)).permute(0, 3, 1, 2).contiguous().cuda()
                    with torch.inference_mode(), torch.device("cuda"):
                        pred = self.model.detect_smpl_batched(
                            t_b, default_fov_degrees=fov_y_deg, num_aug=1,
                            detector_threshold=0.16, suppress_implausible_poses=False,
                        )
                    for bi, k in enumerate(idxs):
                        has_p = ("pose" in pred) and (len(pred["pose"][bi]) > 0)
                        if not has_p and self.has_estimate and last_box is not None:
                            with torch.inference_mode(), torch.device("cuda"):
                                p1 = self.model.estimate_smpl_batched(
                                    t_b[bi : bi + 1], [torch.from_numpy(last_box[None, :4]).cuda()],
                                    default_fov_degrees=fov_y_deg, num_aug=1, model_name="smpl",
                                )
                            if "pose" in p1 and len(p1["pose"][0]) > 0:
                                pose_72 = p1["pose"][0][0].cpu().numpy()
                                j3_mm = p1["joints3d"][0][0].cpu().numpy()
                                j2_px = p1["joints2d"][0][0].cpu().numpy()
                                sc_v = 0.85
                                has_p = True
                        elif has_p:
                            pick = 0
                            if "boxes" in pred and len(pred["boxes"][bi]) > 1:
                                bs = pred["boxes"][bi].cpu().numpy()
                                pick = int(np.argmax(bs[:, 4] * np.sqrt(np.maximum(1.0, bs[:, 2] * bs[:, 3]))))
                            pose_72 = pred["pose"][bi][pick].cpu().numpy()
                            j3_mm = pred["joints3d"][bi][pick].cpu().numpy()
                            j2_px = pred["joints2d"][bi][pick].cpu().numpy()
                            sc_v = float(pred["boxes"][bi][pick, 4].item()) if ("boxes" in pred and pred["boxes"][bi].shape[1] >= 5) else 0.95
                        if has_p:
                            rot = retarget_smpl24_to_gnm64(pose_72, engine, self.q_rest)
                            jw = self._quick_fk(engine, rot)
                            cam_t = solve_cam_t_from_nlf_joints(jw, j3_mm, j2_px, engine.joint_idx, Wi, Hi, fov_y_deg=fov_y_deg)
                            rot_all[k] = rot
                            cam_t_all[k] = cam_t
                            scores[k] = sc_v
                            valid[k] = True
                            x0, x1 = float(j2_px[:, 0].min()), float(j2_px[:, 0].max())
                            y0, y1 = float(j2_px[:, 1].min()), float(j2_px[:, 1].max())
                            bw, bh = max(60.0, x1 - x0), max(60.0, y1 - y0)
                            last_box = np.array([
                                max(0.0, x0 - bw * 0.25), max(0.0, y0 - bh * 0.20),
                                min(float(Wi), x1 + bw * 0.25) - max(0.0, x0 - bw * 0.25),
                                min(float(Hi), y1 + bh * 0.20) - max(0.0, y0 - bh * 0.20),
                            ], dtype=np.float32)
                    buf.clear()
                    idxs.clear()
                    self.bake_status = f"BAKING NLF {fi}/{N} ({100*fi//N}%)"
            cap.release()

            # Fill any missed frames + gentle 3-tap quaternion smoothing
            vidx = np.flatnonzero(valid)
            if len(vidx) > 0 and len(vidx) < N:
                for k in range(N):
                    if valid[k]:
                        continue
                    pos = int(np.searchsorted(vidx, k))
                    i0 = vidx[0] if pos == 0 else (vidx[-1] if pos >= len(vidx) else vidx[pos - 1])
                    rot_all[k] = rot_all[i0]
                    cam_t_all[k] = cam_t_all[i0]
            if N >= 3:
                q = axis_angle_to_quat(rot_all)
                for k in range(1, N):
                    dots = np.sum(q[k - 1] * q[k], axis=-1, keepdims=True)
                    q[k] = np.where(dots < 0.0, -q[k], q[k])
                q_s = q.copy()
                q_s[1:-1] = 0.18 * q[:-2] + 0.64 * q[1:-1] + 0.18 * q[2:]
                q_s /= np.maximum(1e-8, np.linalg.norm(q_s, axis=-1, keepdims=True))
                rot_all = quat_to_axis_angle(q_s)
                cam_t_all[1:-1] = 0.18 * cam_t_all[:-2] + 0.64 * cam_t_all[1:-1] + 0.18 * cam_t_all[2:]

            out_p = self.cache_file_for(mp)
            np.savez_compressed(str(out_p), rot_all=rot_all, cam_t_all=cam_t_all, scores=scores)
            self._cache_path = None  # force reload on next frame
            self.bake_status = f"BAKED OK ({N}f) -> {out_p.name}"
            print(f"[NLF Bake] Saved {out_p}")
        except Exception as e:
            self.bake_status = f"BAKE ERR: {e}"
            print(f"[NLF Bake] Error: {e}")
        finally:
            self.bake_running = False

