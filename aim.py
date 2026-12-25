"""
Ghost Ball & Aim Line Calculator
"""

import math
from typing import Optional, Tuple, List, Dict


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calculate_ghost_ball(
    cue_center: Tuple[int, int],
    target_center: Tuple[int, int],
    pocket_center: Tuple[int, int],
    ball_radius: float
) -> Optional[Tuple[float, float]]:
    """
    Hitung posisi Ghost Ball agar target ball masuk ke pocket.
    """
    dx = pocket_center[0] - target_center[0]
    dy = pocket_center[1] - target_center[1]
    dist = math.hypot(dx, dy)

    if dist < 1e-5:
        return None

    dx /= dist
    dy /= dist

    ghost_x = target_center[0] - dx * (2 * ball_radius)
    ghost_y = target_center[1] - dy * (2 * ball_radius)

    return (ghost_x, ghost_y)


def find_best_pocket(
    target_center: Tuple[int, int],
    pockets: List[Dict],
    cue_center: Tuple[int, int]
) -> Optional[Dict]:
    if not pockets:
        return None

    best = None
    best_score = float("inf")

    for p in pockets:
        pc = p["center"]
        dist_to_pocket = distance(target_center, pc)
        score = dist_to_pocket

        if score < best_score:
            best_score = score
            best = p

    return best


def get_aim_data(detections: List[Dict], default_radius: float = 18.0):
    cue = None
    targets = []
    pockets = []

    for det in detections:
        name = det["class_name"]
        if name == "cue_ball":
            cue = det
        elif name in ["ball", "eight_ball"]:
            targets.append(det)
        elif name == "pockets":
            pockets.append(det)

    result = {
        "cue": cue,
        "targets": targets,
        "pockets": pockets,
        "ghost_balls": []
    }

    if cue is None or not targets or not pockets:
        return result

    cue_center = tuple(cue["center"])
    ball_radius = cue.get("radius", default_radius)

    for target in targets:
        target_center = tuple(target["center"])
        best_pocket = find_best_pocket(target_center, pockets, cue_center)

        if best_pocket is None:
            continue

        ghost = calculate_ghost_ball(
            cue_center,
            target_center,
            tuple(best_pocket["center"]),
            ball_radius
        )

        if ghost is None:
            continue

        result["ghost_balls"].append({
            "target": target,
            "pocket": best_pocket,
            "ghost_pos": ghost,
            "cue_center": cue_center,
            "target_center": target_center,
            "pocket_center": tuple(best_pocket["center"]),
            "radius": ball_radius
        })

    return result
