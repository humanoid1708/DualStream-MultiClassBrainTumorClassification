import os
import torch
import imagehash
from PIL import Image
from tqdm import tqdm
from pathlib import Path

def run_phash_filter(data_dir, hash_size=8, threshold=2):
    """
    Step 1: Data Curation & Integrity (The pHash Filter)
    Purges near-identical images to ensure 'Honest Accuracy'.
    """
    categories = ['glioma', 'meningioma', 'pituitary', 'notumor']
    dataset_report = {}
    
    print(f"--- Starting pHash Filter (Threshold Hamming Distance < {threshold}) ---")
    
    for category in categories:
        category_path = Path(data_dir) / category
        image_files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
        
        unique_hashes = []
        keep_paths = []
        purged_count = 0
        
        print(f"Processing {category} ({len(image_files)} images)...")
        
        for img_path in tqdm(image_files, desc=f"Scanning {category}"):
            try:
                # Load image and generate 64-bit Perceptual Hash
                with Image.open(img_path) as img:
                    current_hash = imagehash.phash(img, hash_size=hash_size)
                
                is_duplicate = False
                
                # Check Hamming Distance against already accepted images
                for existing_hash in unique_hashes:
                    if (current_hash - existing_hash) < threshold:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    unique_hashes.append(current_hash)
                    keep_paths.append(img_path)
                else:
                    purged_count += 1
                    os.remove(img_path) 
                    
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        dataset_report[category] = {
            "Original": len(image_files),
            "Purged": purged_count,
            "Clean": len(keep_paths)
        }

    # --- Final Clinical Integrity Report ---
    print("\n" + "="*30)
    print("STEP 1: INTEGRITY REPORT")
    print("="*30)
    for cat, counts in dataset_report.items():
        print(f"{cat.upper():12} | Original: {counts['Original']} | Purged: {counts['Purged']} | Final: {counts['Clean']}")
    print("="*30)
    
    return dataset_report

run_phash_filter('Location/of/Data/on/local/system') # Change this