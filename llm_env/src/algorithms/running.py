"""
Running Stitch Generator.

Generates running stitches along a path.
"""

import numpy as np
from typing import List, Tuple

def generate_running_stitches(
    path: np.ndarray,
    stitch_length: float = 25.0,  # 2.5mm
    is_closed: bool = True
) -> List[Tuple[float, float, int]]:
    """
    Generate running stitches along a path.
    
    Args:
        path: Nx2 array of points
        stitch_length: Target stitch length (0.1mm units)
        is_closed: Whether to close the loop
        
    Returns:
        List of (x, y, command) tuples
    """
    if len(path) < 2:
        return []
    
    stitches = []
    
    # Add first point
    stitches.append((path[0][0], path[0][1], 5))  # Jump to start
    
    points = list(path)
    if is_closed and not np.allclose(path[0], path[-1]):
        points.append(path[0])
        
    for i in range(len(points) - 1):
        p1 = np.array(points[i])
        p2 = np.array(points[i+1])
        
        dist = np.linalg.norm(p2 - p1)
        
        if dist <= stitch_length:
            stitches.append((p2[0], p2[1], 0))
        else:
            # Subdivide
            n_segments = int(np.ceil(dist / stitch_length))
            for j in range(1, n_segments + 1):
                t = j / n_segments
                p = p1 + (p2 - p1) * t
                stitches.append((p[0], p[1], 0))
                
    return stitches
