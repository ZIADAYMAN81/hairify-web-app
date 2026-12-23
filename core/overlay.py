import numpy as np
from PIL import Image

def load_rgba_image(path):
    """
    Helper to load an RGBA image as a NumPy array.
    """
    img = Image.open(path).convert('RGBA')
    return np.array(img)

def overlay_hairstyle(base_array, hairstyle_array, alpha=0.8):
    """
    Overlays a hairstyle array (RGBA) onto a base array (RGB) using NumPy.
    """
    base_h, base_w, _ = base_array.shape
    hair_h, hair_w, _ = hairstyle_array.shape
    
    # Calculate offset to top-center
    offset_x = (base_w - hair_w) // 2
    offset_y = 0
    
    # Create result array
    result = base_array.copy()
    
    # Determine overlap region
    y1, y2 = max(0, offset_y), min(base_h, offset_y + hair_h)
    x1, x2 = max(0, offset_x), min(base_w, offset_x + hair_w)
    
    hy1, hy2 = max(0, -offset_y), min(hair_h, base_h - offset_y)
    hx1, hx2 = max(0, -offset_x), min(hair_w, base_w - offset_x)
    
    if y1 >= y2 or x1 >= x2:
        return result

    # Extract regions
    hair_region = hairstyle_array[hy1:hy2, hx1:hx2]
    
    # Alpha blending using NumPy vectorized operations
    # hair_region is (H, W, 4) -> R, G, B, A
    hair_rgb = hair_region[:, :, :3]
    hair_alpha = (hair_region[:, :, 3] / 255.0) * alpha
    hair_alpha = np.expand_dims(hair_alpha, axis=-1) # (H, W, 1)
    
    bg_region = result[y1:y2, x1:x2]
    
    # Blending formula: out = alpha * fg + (1 - alpha) * bg
    blended = (hair_alpha * hair_rgb + (1 - hair_alpha) * bg_region).astype(np.uint8)
    
    result[y1:y2, x1:x2] = blended
    return result
