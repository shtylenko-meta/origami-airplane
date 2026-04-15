"""
Origami airplane folding simulator — starter file.

The Paper class and all helper functions are fully implemented.
Your task: complete the TODO sections at the bottom to execute the
six folding steps that turn a flat square into a dart paper airplane.

Run this file to produce fold_log.json:
    python3 starter.py
"""

import json
import numpy as np
from typing import List, Tuple, Optional, Union


# ---------------------------------------------------------------------------
# Paper mesh — tracks vertices and faces, supports crease subdivision
# ---------------------------------------------------------------------------

class Paper:
    """Represents a paper sheet with vertices and faces for origami folding."""

    def __init__(self):
        self.verts = np.array([
            [-1., -1., 0.],
            [ 1., -1., 0.],
            [ 1.,  1., 0.],
            [-1.,  1., 0.],
        ])
        self.faces = [[0, 1, 2, 3]]
        # V0 stores the *original* 2D position of every vertex (never rotated).
        # Use V0 to build selection masks — it stays flat even after 3D folds.
        self.V0 = self.verts[:, :2].copy()

    def _find_or_add(self, p: np.ndarray, p3d: Optional[List[float]] = None) -> int:
        """Find existing vertex near 2D point p, or add a new one."""
        if p3d is None:
            p3d = [p[0], p[1], 0.0]
        distances = np.linalg.norm(self.V0 - p, axis=1)
        matches = np.where(distances < 1e-8)[0]
        if len(matches) > 0:
            return matches[0]
        self.V0 = np.vstack([self.V0, p])
        self.verts = np.vstack([self.verts, p3d])
        return len(self.V0) - 1

    def add_crease(self, a: Union[Tuple, List], b: Union[Tuple, List]) -> None:
        """Add a crease line from a to b, splitting any faces that cross it."""
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        ab = b - a

        def side(p: np.ndarray) -> float:
            return ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])

        new_faces = []
        for face in self.faces:
            pts = self.V0[face]
            s = np.array([side(p) for p in pts])

            if np.all(s > 1e-9) or np.all(s < -1e-9):
                new_faces.append(face)
                continue

            left, right = [], []
            n = len(face)
            for i in range(n):
                i0 = face[i]
                i1 = face[(i + 1) % n]
                p0, p1 = pts[i], pts[(i + 1) % n]
                s0, s1 = s[i], s[(i + 1) % n]

                if s0 >= -1e-9:
                    left.append(i0)
                if s0 <= 1e-9:
                    right.append(i0)

                if s0 * s1 < -1e-12:
                    t = s0 / (s0 - s1)
                    p2d = p0 + t * (p1 - p0)
                    p3d = self.verts[i0] + t * (self.verts[i1] - self.verts[i0])
                    idx = self._find_or_add(p2d, p3d)
                    left.append(idx)
                    right.append(idx)

            def clean(poly):
                out = []
                for v in poly:
                    if not out or out[-1] != v:
                        out.append(v)
                if len(out) > 1 and out[0] == out[-1]:
                    out.pop()
                return out

            left, right = clean(left), clean(right)
            if len(left) >= 3:
                new_faces.append(left)
            if len(right) >= 3:
                new_faces.append(right)

        self.faces = new_faces


# ---------------------------------------------------------------------------
# Rotation — Rodrigues' formula applied to masked vertices
# ---------------------------------------------------------------------------

def rotate_vertices(pts: np.ndarray, p1, p2, ang: float, mask: np.ndarray) -> None:
    """Rotate points in pts around the 3D axis p1->p2 by ang radians, only where mask is True."""
    if not np.any(mask):
        return
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    axis = p2 - p1
    axis /= np.linalg.norm(axis)
    v = pts[mask] - p1
    c, s = np.cos(ang), np.sin(ang)
    pts[mask] = (v * c
                 + np.cross(axis, v) * s
                 + axis * np.dot(v, axis)[:, None] * (1 - c)
                 + p1)


# ---------------------------------------------------------------------------
# Logging helpers — record every crease and rotation for the validator
# ---------------------------------------------------------------------------

steps: list = []


def log_add(paper: Paper, a, b) -> None:
    """Add a crease and log the resulting mesh state."""
    paper.add_crease(a, b)
    steps.append({
        "type": "add_crease",
        "line": [list(map(float, a)), list(map(float, b))],
        "vertices": paper.verts.tolist(),
        "faces": [paper.verts[f].tolist() for f in paper.faces],
    })


def log_rotate(paper: Paper, p1, p2, angle: float, mask: np.ndarray, name: str) -> None:
    """Log a rotation, automatically splitting into <=10-degree micro-steps."""
    max_angle = 10.0 * np.pi / 180.0
    num_steps = max(1, int(np.ceil(abs(angle) / max_angle)))
    step_angle = angle / num_steps

    for i in range(num_steps):
        faces_before = [paper.verts[f].tolist() for f in paper.faces]
        rotate_vertices(paper.verts, p1, p2, step_angle, mask)
        faces_after = [paper.verts[f].tolist() for f in paper.faces]
        step_name = f"{name}_part_{i+1}" if num_steps > 1 else name
        steps.append({
            "type": "rotate",
            "name": step_name,
            "axis": [list(map(float, p1)), list(map(float, p2))],
            "angle": float(step_angle),
            "faces_before_rotation": faces_before,
            "faces_after_rotation": faces_after,
        })


def get_3d(paper: Paper, p2d) -> np.ndarray:
    """Look up the current 3D position of the vertex closest to a 2D point."""
    p2d = np.asarray(p2d, float)
    distances = np.linalg.norm(paper.V0 - p2d, axis=1)
    return paper.verts[np.argmin(distances)].copy()


# ===========================================================================
#  YOUR TASK — complete the six folding steps below
# ===========================================================================

paper = Paper()
start_faces = [paper.verts[f].tolist() for f in paper.faces]

# After each fold you should apply a small Z-offset to the folded layer
# (e.g. paper.verts[:, 2] += mask * 0.003) to prevent coplanar overlap.

# Helper reminder: paper.V0[:, 0] gives the original X coords of all
# vertices, paper.V0[:, 1] gives original Y.  Use these (not paper.verts)
# to build boolean masks, because V0 stays in the flat 2D reference frame
# even after 3D rotations.

# --- Step 1: Fold left nose corner onto body ---
# Crease from (-1, 0) to (0, 1).  Rotate the top-left triangle 180 degrees
# around this crease so it folds flat onto the body.
# TODO


# --- Step 2: Fold right nose corner onto body ---
# Crease from (1, 0) to (0, 1).  Rotate the top-right triangle 180 degrees
# around this crease so it folds flat onto the body.
# TODO


# --- Step 3: Fold left half upward ---
# Crease along the centerline from (0, -1) to (0, 1).
# Rotate the entire left half (original X < 0) by -90 degrees around the
# centerline so it stands up.
# TODO


# --- Step 4: Fold right half upward ---
# Same centerline axis.  Rotate the entire right half (original X >= 0)
# by +90 degrees so it stands up on the other side.
# TODO


# --- Step 5: Fold left wing down ---
# Add creases from (0, 1) to (-0.6, -1) and from (0, 1) to (-1, 0.7)
# to define the wing boundary.  Build a mask for the left wing panels
# and rotate them downward (~2.2 radians) around the wing crease.
# TODO


# --- Step 6: Fold right wing down ---
# Add creases from (0, 1) to (0.6, -1) and from (0, 1) to (1, 0.7)
# to define the wing boundary.  Build a mask for the right wing panels
# and rotate them downward (~-2.2 radians) around the wing crease.
# TODO


# ===========================================================================
#  Write output — do not modify below this line
# ===========================================================================

final_faces = [paper.verts[f].tolist() for f in paper.faces]

with open("fold_log.json", "w") as f:
    json.dump({
        "start_faces": start_faces,
        "steps": steps,
        "final_faces": final_faces,
    }, f, indent=2)

print(f"Saved {len(steps)} steps to fold_log.json")
print(f"Final mesh: {len(paper.verts)} vertices, {len(paper.faces)} faces")
