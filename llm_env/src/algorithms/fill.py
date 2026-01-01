"""
Fill Stitch Generator.

Generates parallel fill stitches (tatami) for a given polygon.
"""

import numpy as np
from typing import List, Tuple, Optional


def generate_fill_stitches(
    polygon: np.ndarray,
    angle: float,
    density: float,
    stitch_length: float = 40.0,  # 4.0mm
    spacing: float = 4.0,         # 0.4mm line spacing
    underlay: bool = True
) -> List[Tuple[float, float, int]]:
    """
    Generate fill stitches for a polygon.
    
    Args:
        polygon: Nx2 array of polygon vertices
        angle: Fill angle in radians
        density: Stitch density (affects spacing)
        stitch_length: Maximum stitch length (0.1mm units)
        spacing: Spacing between lines (0.1mm units)
        underlay: Whether to generate underlay stitches
        
    Returns:
        List of (x, y, command) tuples
    """
    if len(polygon) < 3:
        return []
    
    # Adjust spacing based on density
    # Base density ~ 4 stitches/mm² -> spacing 0.4mm
    if density > 0:
        spacing = max(2.0, 10.0 / density)  # Simple heuristic
    
    # Rotate polygon to align with X-axis for easier scanning
    c, s = np.cos(-angle), np.sin(-angle)
    R = np.array([[c, -s], [s, c]])
    
    rotated_poly = polygon @ R.T
    
    # Get bounds
    min_y = np.min(rotated_poly[:, 1])
    max_y = np.max(rotated_poly[:, 1])
    
    # Create inverse rotation matrix
    inv_R = np.array([[c, s], [-s, c]])
    
    stitches = []
    
    # Generate scanlines for main fill (needed for bounds/logic, but used later)
    y_coords = np.arange(min_y, max_y, spacing)
    
    # Underlay (sparse lattice/cross-hatch)
    if underlay:
        # For underlay, we can do a perpendicular pass or just a sparse parallel pass
        # The original code's `angle + np.pi/2` suggested perpendicular, but the y-bounds 
        # were from the parallel rotation. Let's do a sparse parallel pass for safety/simplicity
        # consistent with the prepared coordinates.
        underlay_spacing = spacing * 8
        u_y_coords = np.arange(min_y, max_y, underlay_spacing)
        
        # Generate underlay points in rotated space
        u_points = _scanline_fill(rotated_poly, u_y_coords, stitch_length * 2)
        
        # Rotate back
        if u_points:
            u_points_ary = np.array(u_points)
            u_orig = u_points_ary @ inv_R.T
            
            # Add to result
            for i, p in enumerate(u_orig):
                cmd = 0 # STITCH
                if i == 0: cmd = 5 # JUMP
                stitches.append((p[0], p[1], cmd))

    # Main fill
    # Generate points in rotated space
    fill_points = _scanline_fill(rotated_poly, y_coords, stitch_length)
    
    # Rotate back
    if fill_points:
        f_points_ary = np.array(fill_points)
        f_orig = f_points_ary @ inv_R.T
        
        # Add to result
        start_idx = len(stitches)
        for i, p in enumerate(f_orig):
            cmd = 0 # STITCH
            if i == 0 and start_idx == 0: cmd = 5 # JUMP
            stitches.append((p[0], p[1], cmd))
            
    return stitches


def _scanline_fill(poly, y_coords, stitch_length):
    """
    Generate scanline fill points for a polygon.
    
    Args:
        poly: Nx2 array of vertices (already rotated if needed)
        y_coords: Array of Y-coordinates to scan
        stitch_length: Maximum stitch length
        
    Returns:
        List of [x, y] points
    """
    all_points = []
    
    for i, y in enumerate(y_coords):
        # Intersect horizontal line y with polygon
        intersections = _get_intersections(poly, y)
        
        if not intersections:
            continue
            
        # Sort by x
        intersections.sort()
        
        # Create segments
        for j in range(0, len(intersections), 2):
            if j + 1 < len(intersections):
                x1, x2 = intersections[j], intersections[j+1]
                
                # Generate points along segment
                dist = x2 - x1
                if dist <= 0: continue
                
                n_points = int(np.ceil(dist / stitch_length))
                if n_points < 1: n_points = 1
                
                segment_points = []
                for k in range(n_points + 1):
                    t = k / n_points
                    x = x1 + dist * t
                    
                    # Add stagger offset for tatami effect (only on main fill, but harmless on underlay)
                    # We trigger stagger on odd lines
                    if i % 2 == 1:
                        # Shift by half stitch length
                        x += stitch_length / 2
                        # Clamp to segment end
                        if x > x2: x = x2
                    
                    segment_points.append([x, y])
                
                # Zigzag direction (alternating lines)
                if i % 2 == 1:
                    segment_points.reverse()
                
                all_points.extend(segment_points)
                
    return all_points


def _get_intersections(poly, y):
    """Find X-intersections of a horizontal line with a polygon."""
    intersections = []
    n = len(poly)
    
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        
        if (p1[1] > y) != (p2[1] > y):
            x = (p2[0] - p1[0]) * (y - p1[1]) / (p2[1] - p1[1]) + p1[0]
            intersections.append(x)
            
    return intersections
