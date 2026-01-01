import numpy as np
import cv2
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import torch

from ..data.dst_parser import StitchSequence, Stitch, StitchCommand
from ..algorithms.fill import generate_fill_stitches
from ..algorithms.satin import generate_satin_stitches
from ..algorithms.running import generate_running_stitches
from ..algorithms.optimizer import optimize_path_order

class EmbroideryGenerator:
    """
    Generates embroidery designs from model predictions.
    """
    
    def __init__(self, image_size: int = 512):
        self.image_size = image_size
        
    def generate(
        self,
        stitch_type_map: np.ndarray,
        direction_map: np.ndarray,
        density_map: np.ndarray,
        color_map: np.ndarray,
        scale_factor: float = 1.0
    ) -> StitchSequence:
        """
        Generate stitch sequence from semantic maps.
        
        Args:
            stitch_type_map: (H, W) array of stitch types
            direction_map: (2, H, W) array of direction vectors (sin, cos)
            density_map: (H, W) array of density values
            color_map: (H, W) array of color indices
            scale_factor: Scale factor to convert pixels to 0.1mm units
            
        Returns:
            StitchSequence object
        """
        # 1. Extract regions from maps
        regions = self._extract_regions(
            stitch_type_map,
            direction_map,
            density_map,
            color_map
        )
        
        # 2. Optimize printing order
        ordered_regions = optimize_path_order(regions)
        
        # 3. Generate stitches for each region
        all_stitches = []
        current_color = -1
        
        for region in ordered_regions:
            # Add color change if needed
            if region['color_index'] != current_color:
                if current_color != -1:
                    # Trim before color change
                    if all_stitches:
                        last = all_stitches[-1]
                        all_stitches.append(Stitch(last.x, last.y, StitchCommand.TRIM, current_color))
                        all_stitches.append(Stitch(last.x, last.y, StitchCommand.COLOR_CHANGE, region['color_index']))
                current_color = region['color_index']
            
            # Generate stitches
            stitches = self._generate_region_stitches(region, scale_factor)
            
            # Add to sequence
            for x, y, cmd_val in stitches:
                # Map command value to enum
                if cmd_val == 0: cmd = StitchCommand.STITCH
                elif cmd_val == 5: cmd = StitchCommand.JUMP
                else: cmd = StitchCommand.STITCH
                
                all_stitches.append(Stitch(x, y, cmd, current_color))
                
        # Create sequence
        seq = StitchSequence(stitches=all_stitches)
        seq.compute_metadata()
        return seq
    
    def _extract_regions(
        self,
        stitch_type_map: np.ndarray,
        direction_map: np.ndarray,
        density_map: np.ndarray,
        color_map: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Extract vector regions from raster maps."""
        regions = []
        
        # Get unique colors
        unique_colors = np.unique(color_map)
        
        for color_idx in unique_colors:
            if color_idx == 0: continue # Skip background if 0 is background
            
            # Mask for this color
            color_mask = (color_map == color_idx).astype(np.uint8)
            
            # Find connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
            
            for i in range(1, num_labels): # Skip background
                # Get mask for this component
                component_mask = (labels == i).astype(np.uint8)
                
                # Get dominant stitch type
                masked_types = stitch_type_map[component_mask == 1]
                if len(masked_types) == 0: continue
                
                # Mode of stitch type
                counts = np.bincount(masked_types.flatten())
                stitch_type = np.argmax(counts)
                
                if stitch_type == 0: continue # Skip 'none' stitch type
                
                # Get average density
                density = np.mean(density_map[component_mask == 1])
                
                # Get average direction
                # direction_map is (2, H, W) -> (sin, cos)
                sin_vals = direction_map[0][component_mask == 1]
                cos_vals = direction_map[1][component_mask == 1]
                avg_sin = np.mean(sin_vals)
                avg_cos = np.mean(cos_vals)
                angle = np.arctan2(avg_sin, avg_cos)
                
                # Get contour (polygon)
                contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    if cv2.contourArea(contour) < 50: continue # Skip tiny noise
                    
                    # Simplify contour
                    epsilon = 0.005 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    regions.append({
                        'polygon': approx.reshape(-1, 2),
                        'stitch_type': stitch_type,
                        'color_index': int(color_idx),
                        'density': float(density),
                        'angle': float(angle),
                        'centroid': centroids[i]
                    })
                    
        return regions

    def _generate_region_stitches(
        self,
        region: Dict[str, Any],
        scale: float
    ) -> List[Tuple[float, float, int]]:
        """Generate stitches for a single region."""
        polygon = region['polygon'] * scale
        stitch_type = region['stitch_type']
        
        # StitchType Enum: 0=None, 1=Fill, 2=Satin, 3=Running
        
        if stitch_type == 1: # Fill
            return generate_fill_stitches(
                polygon,
                angle=region['angle'],
                density=region['density']
            )
        elif stitch_type == 2: # Satin
            return generate_satin_stitches(
                polygon,
                density=region['density']
            )
        elif stitch_type == 3: # Running
            return generate_running_stitches(
                polygon,
                is_closed=True
            )
        
        return []
