"""
Satin Stitch Generator.

Generates zigzag satin stitches for column-like regions.
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.spatial import Voronoi

def generate_satin_stitches(
    polygon: np.ndarray,
    density: float = 4.0,
    spacing: float = 4.0,  # 0.4mm
    min_width: float = 10.0,
    max_width: float = 100.0  # 10mm max for satin
) -> List[Tuple[float, float, int]]:
    """
    Generate satin stitches for a polygon.
    
    Requires finding the "rails" (sides) of the shape.
    """
    if len(polygon) < 3:
        return []
    
    # 1. Identify rails (long sides)
    # For MVP, we'll use a simplified approach:
    # Assume polygon is roughly rectangular or strip-like
    
    # Find principal axis
    center = np.mean(polygon, axis=0)
    centered = polygon - center
    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    
    # Major axis is direction of the column
    major_axis = vecs[:, 1]
    minor_axis = vecs[:, 0]
    
    # Rotate to align major axis with Y
    angle = np.arctan2(major_axis[1], major_axis[0])
    c, s = np.cos(-angle), np.sin(-angle)
    R = np.array([[c, -s], [s, c]])
    inv_R = np.array([[c, s], [-s, c]])
    
    rotated = centered @ R.T
    
    # Split into left and right rails based on X coordinate
    # This is a heuristic and works for simple shapes
    left_rail = []
    right_rail = []
    
    for p in rotated:
        if p[0] < 0:
            left_rail.append(p)
        else:
            right_rail.append(p)
            
    # Sort by Y
    left_rail.sort(key=lambda p: p[1])
    right_rail.sort(key=lambda p: p[1])
    
    if not left_rail or not right_rail:
        return []
    
    # Interpolate rails to have same number of points
    n_steps = int((np.max(rotated[:, 1]) - np.min(rotated[:, 1])) / spacing)
    if n_steps < 2: n_steps = 2
    
    y_vals = np.linspace(np.min(rotated[:, 1]), np.max(rotated[:, 1]), n_steps)
    
    left_interp = np.interp(y_vals, [p[1] for p in left_rail], [p[0] for p in left_rail])
    right_interp = np.interp(y_vals, [p[1] for p in right_rail], [p[0] for p in right_rail])
    
    # Generate zigzag
    stitches = []
    for i in range(n_steps):
        # Left point
        p1 = np.array([left_interp[i], y_vals[i]])
        # Right point
        p2 = np.array([right_interp[i], y_vals[i]])
        
        # Rotate back and add center
        orig_p1 = (p1 @ inv_R.T) + center
        orig_p2 = (p2 @ inv_R.T) + center
        
        stitches.append((orig_p1[0], orig_p1[1], 0))
        stitches.append((orig_p2[0], orig_p2[1], 0))
        
    # Add jump to start
    if stitches:
        stitches[0] = (stitches[0][0], stitches[0][1], 5)
        
    return stitches
