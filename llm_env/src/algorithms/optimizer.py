"""
Path Optimizer.

Optimizes the order of stitching regions to minimize jumps and travel time.
"""

import numpy as np
from typing import List, Dict, Any

def optimize_path_order(regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Optimize the order of regions.
    
    Simple greedy TSP approach:
    1. Group by color
    2. Within color, find nearest neighbor
    """
    if not regions:
        return []
    
    # Group by color
    color_groups = {}
    for r in regions:
        c = r['color_index']
        if c not in color_groups:
            color_groups[c] = []
        color_groups[c].append(r)
        
    sorted_colors = sorted(color_groups.keys())
    
    ordered_regions = []
    current_pos = np.array([0.0, 0.0])
    
    for color in sorted_colors:
        group = color_groups[color]
        
        while group:
            # Find nearest region start point
            best_idx = -1
            min_dist = float('inf')
            
            for i, r in enumerate(group):
                # Use centroid as proxy for start
                centroid = np.array(r['centroid'])
                dist = np.linalg.norm(centroid - current_pos)
                
                if dist < min_dist:
                    min_dist = dist
                    best_idx = i
            
            # Add best region
            best_region = group.pop(best_idx)
            ordered_regions.append(best_region)
            current_pos = np.array(best_region['centroid'])
            
    return ordered_regions
