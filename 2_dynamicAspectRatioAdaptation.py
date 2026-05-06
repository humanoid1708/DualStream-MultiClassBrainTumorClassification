import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def apply_dara_high_res(input_dir, output_dir, target_size=512):
    """
    Step 2: Dynamic Aspect-Ratio Adaptation (DARA)
    Standardizes all images to 512x512 while preserving tumor geometry.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    categories = ['glioma', 'meningioma', 'pituitary', 'notumor']

    print(f"--- DARA High-Res Pipeline: Target {target_size}x{target_size} ---")

    for category in categories:
        cat_input = input_path / category
        cat_output = output_path / category
        cat_output.mkdir(parents=True, exist_ok=True)
        
        # Pulling files from your 'Clean' dataset from Step 1
        images = list(cat_input.glob('*.jpg')) + list(cat_input.glob('*.png'))
        
        for img_path in tqdm(images, desc=f"Processing {category}"):
            img = cv2.imread(str(img_path))
            if img is None: continue
            
            h, w = img.shape[:2]

            # This ensures the longest dimension becomes exactly 512
            # Small images (150px) are upscaled; Large images (1920px) are downscaled.
            scale = target_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            
            # Lanczos is slower but superior for medical textures/edges.
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

            # Apply Letterbox Padding to create 512x512 Square
            delta_w = target_size - new_w
            delta_h = target_size - new_h
            
            # Divide padding evenly to center the brain/tumor
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)

            # Pad with absolute black (0) - This is mathematically 'null' for the model
            dara_img = cv2.copyMakeBorder(
                resized_img, top, bottom, left, right, 
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )

            cv2.imwrite(str(cat_output / img_path.name), dara_img)

    print(f"\nSuccess: High-res dataset ready at {output_dir}")

# To run:
apply_dara_high_res('Cleaned_Data', 'DARA_512_Data', target_size=512)