"""
Ghost Ball & Aim Line Calculator
"""

import math
from typing import Optional, Tuple, List, Dict

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def calculate_ghost_ball(cue_center, target_center, pocket_center, ball_radius):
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

def find_best_pocket(target_center, pockets, cue_center):
    if not pockets:
        return None
    best = None
    best_score = float('inf')
    for p in pockets:
        score = distance(target_center, p['center'])
        if score < best_score:
            best_score = score
            best = p
    return best

def get_aim_data(detections, default_radius=18.0):
    cue = None
    targets = []
    pockets = []
    for det in detections:
        name = det['class_name']
        if name == 'cue_ball':
            cue = det
        elif name in ['ball', 'eight_ball']:
            targets.append(det)
        elif name == 'pockets':
            pockets.append(det)
    result = {'cue': cue, 'targets': targets, 'pockets': pockets, 'ghost_balls': []}
    if cue is None or not targets or not pockets:
        return result
    cue_center = tuple(cue['center'])
    ball_radius = cue.get('radius', default_radius)
    for target in targets:
        target_center = tuple(target['center'])
        best_pocket = find_best_pocket(target_center, pockets, cue_center)
        if best_pocket is None:
            continue
        ghost = calculate_ghost_ball(cue_center, target_center, tuple(best_pocket['center']), ball_radius)
        if ghost is None:
            continue
        result['ghost_balls'].append({
            'target': target, 'pocket': best_pocket, 'ghost_pos': ghost,
            'cue_center': cue_center, 'target_center': target_center,
            'pocket_center': tuple(best_pocket['center']), 'radius': ball_radius
        })
    return result

def predict_cue_path(cue_center, direction, power, table_bounds, ball_radius=18.0, max_bounces=2):
    if power < 0.05:
        return [cue_center]
    dx, dy = direction
    dist = math.hypot(dx, dy)
    if dist < 1e-5:
        return [cue_center]
    dx /= dist
    dy /= dist
    travel_distance = power * 800.0
    x, y = float(cue_center[0]), float(cue_center[1])
    x1, y1, x2, y2 = table_bounds
    points = [(x, y)]
    remaining = travel_distance
    bounces = 0
    while remaining > 5 and bounces <= max_bounces:
        if dx > 0: dist_x = (x2 - ball_radius - x) / dx
        elif dx < 0: dist_x = (x1 + ball_radius - x) / dx
        else: dist_x = float('inf')
        if dy > 0: dist_y = (y2 - ball_radius - y) / dy
        elif dy < 0: dist_y = (y1 + ball_radius - y) / dy
        else: dist_y = float('inf')
        step = min(dist_x, dist_y, remaining)
        if step < 1: break
        x += dx * step
        y += dy * step
        remaining -= step
        points.append((x, y))
        if step == dist_x and abs(dx) > 1e-5:
            dx = -dx
            bounces += 1
        elif step == dist_y and abs(dy) > 1e-5:
            dy = -dy
            bounces += 1
    return points

def get_stick_direction(detections, cue_center):
    for det in detections:
        if det['class_name'] == 'taco':
            tx, ty = det['center']
            return (tx - cue_center[0], ty - cue_center[1])
    return None

def predict_shot_path_with_power(cue_center, target_center, pockets, table_bounds, power=0.5, ball_radius=18.0):
    """
    Prediksi jalur dengan panjang berdasarkan power.
    power: 0.0 - 1.0
    """
    points = []
    dx = target_center[0] - cue_center[0]
    dy = target_center[1] - cue_center[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-5:
        return [cue_center]
    dx /= dist
    dy /= dist
    ghost_x = target_center[0] - dx * (2 * ball_radius)
    ghost_y = target_center[1] - dy * (2 * ball_radius)
    points.append(cue_center)
    points.append((ghost_x, ghost_y))
    
    max_extension = 200 + power * 800
    
    best_pocket = None
    best_dist = float('inf')
    for px, py in pockets:
        d = math.hypot(target_center[0] - px, target_center[1] - py)
        if d < best_dist:
            best_dist = d
            best_pocket = (px, py)
    
    if best_pocket and best_dist < max_extension:
        points.append(target_center)
        points.append(best_pocket)
    else:
        x1, y1, x2, y2 = table_bounds
        dir_x = target_center[0] - ghost_x
        dir_y = target_center[1] - ghost_y
        mag = math.hypot(dir_x, dir_y)
        if mag > 1e-5:
            dir_x /= mag
            dir_y /= mag
            ext_x = max(x1, min(x2, target_center[0] + dir_x * max_extension))
            ext_y = max(y1, min(y2, target_center[1] + dir_y * max_extension))
            points.append(target_center)
            points.append((ext_x, ext_y))
    return points

def predict_shot_path_cheto(cue_center, target_center, pockets, table_bounds, ball_radius=18.0):
    return predict_shot_path_with_power(cue_center, target_center, pockets, table_bounds, power=0.7, ball_radius=ball_radius)
