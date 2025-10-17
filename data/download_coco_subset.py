#!/usr/bin/env python3
"""
COCO Dataset Subset Download and Preprocessing Script

This script downloads a subset of the COCO 2017 dataset (10,000 images) and
converts it to a simple image classification format.
"""

import os
import json
import random
import shutil
import requests
import zipfile
from pathlib import Path
from typing import List, Dict, Tuple
import argparse
from tqdm import tqdm
import cv2
import numpy as np
from PIL import Image

def seed_everything(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def download_file(url: str, filename: str, chunk_size: int = 8192) -> None:
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as f, tqdm(
        desc=filename,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

def extract_zip(zip_path: str, extract_to: str) -> None:
    """Extract zip file with progress bar."""
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        members = zip_ref.namelist()
        with tqdm(total=len(members), desc="Extracting") as pbar:
            for member in members:
                zip_ref.extract(member, extract_to)
                pbar.update(1)

class COCOSubsetProcessor:
    """Handles COCO dataset subset creation and preprocessing."""
    
    def __init__(self, data_dir: str = "data", subset_size: int = 10000):
        self.data_dir = Path(data_dir)
        self.subset_size = subset_size
        self.coco_dir = self.data_dir / "coco"
        self.processed_dir = self.data_dir / "coco_classification"
        
        # COCO 2017 URLs
        self.urls = {
            "train_images": "http://images.cocodataset.org/zips/train2017.zip",
            "val_images": "http://images.cocodataset.org/zips/val2017.zip",
            "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        }
        
        # Common COCO categories for classification (80 categories)
        self.coco_categories = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
            'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
            'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
            'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
            'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush'
        ]
    
    def download_dataset(self) -> None:
        """Download COCO 2017 dataset files."""
        print("Downloading COCO 2017 dataset...")
        
        # Create directories
        self.coco_dir.mkdir(parents=True, exist_ok=True)
        
        # Download files
        for name, url in self.urls.items():
            filename = self.coco_dir / f"{name}.zip"
            if not filename.exists():
                print(f"Downloading {name}...")
                download_file(url, str(filename))
            else:
                print(f"{name} already exists, skipping download.")
    
    def extract_dataset(self) -> None:
        """Extract downloaded zip files."""
        print("Extracting dataset files...")
        
        for name in self.urls.keys():
            zip_path = self.coco_dir / f"{name}.zip"
            extract_dir = self.coco_dir / name
            
            if not extract_dir.exists():
                print(f"Extracting {name}...")
                extract_zip(str(zip_path), str(self.coco_dir))
            else:
                print(f"{name} already extracted, skipping.")
    
    def get_image_annotations(self) -> Dict:
        """Load and process COCO annotations."""
        annotations_path = self.coco_dir / "annotations_trainval2017" / "annotations" / "instances_train2017.json"
        
        with open(annotations_path, 'r') as f:
            data = json.load(f)
        
        # Create category id to name mapping
        cat_id_to_name = {cat['id']: cat['name'] for cat in data['categories']}
        
        # Group annotations by image
        image_annotations = {}
        for ann in data['annotations']:
            image_id = ann['image_id']
            if image_id not in image_annotations:
                image_annotations[image_id] = []
            image_annotations[image_id].append(ann['category_id'])
        
        return image_annotations, cat_id_to_name
    
    def select_subset_images(self, image_annotations: Dict) -> List[Tuple]:
        """Select a subset of images for classification."""
        print(f"Selecting {self.subset_size} images from COCO dataset...")
        
        # Filter images that have annotations
        valid_images = []
        for image_id, category_ids in image_annotations.items():
            if category_ids:  # Only images with annotations
                # Get the most frequent category as primary label
                primary_category = max(set(category_ids), key=category_ids.count)
                valid_images.append((image_id, primary_category))
        
        # Randomly sample subset
        random.shuffle(valid_images)
        return valid_images[:self.subset_size]
    
    def create_classification_dataset(self) -> None:
        """Create classification dataset from COCO subset."""
        print("Creating classification dataset...")
        
        # Load annotations
        image_annotations, cat_id_to_name = self.get_image_annotations()
        
        # Select subset
        subset_images = self.select_subset_images(image_annotations)
        
        # Create output directories
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        train_dir = self.processed_dir / "train"
        val_dir = self.processed_dir / "val"
        test_dir = self.processed_dir / "test"
        
        for split_dir in [train_dir, val_dir, test_dir]:
            split_dir.mkdir(exist_ok=True)
        
        # Split dataset (70% train, 20% val, 10% test)
        train_size = int(0.7 * len(subset_images))
        val_size = int(0.2 * len(subset_images))
        
        train_images = subset_images[:train_size]
        val_images = subset_images[train_size:train_size + val_size]
        test_images = subset_images[train_size + val_size:]
        
        # Create label mapping
        unique_categories = sorted(set([cat_id for _, cat_id in subset_images]))
        label_to_idx = {cat_id: idx for idx, cat_id in enumerate(unique_categories)}
        idx_to_label = {idx: cat_id for idx, cat_id in enumerate(unique_categories)}
        
        # Save label mappings
        with open(self.processed_dir / "label_to_idx.json", 'w') as f:
            json.dump(label_to_idx, f, indent=2)
        
        with open(self.processed_dir / "idx_to_label.json", 'w') as f:
            json.dump(idx_to_label, f, indent=2)
        
        with open(self.processed_dir / "category_names.json", 'w') as f:
            category_names = {cat_id: cat_id_to_name[cat_id] for cat_id in unique_categories}
            json.dump(category_names, f, indent=2)
        
        # Process each split
        for split_name, images, split_dir in [
            ("train", train_images, train_dir),
            ("val", val_images, val_dir),
            ("test", test_images, test_dir)
        ]:
            print(f"Processing {split_name} split ({len(images)} images)...")
            
            for image_id, category_id in tqdm(images, desc=f"Processing {split_name}"):
                # Source image path
                image_filename = f"{image_id:012d}.jpg"
                source_path = self.coco_dir / "train2017" / image_filename
                
                if not source_path.exists():
                    source_path = self.coco_dir / "val2017" / image_filename
                
                if not source_path.exists():
                    continue
                
                # Create category directory
                category_dir = split_dir / f"{label_to_idx[category_id]:03d}_{cat_id_to_name[category_id]}"
                category_dir.mkdir(exist_ok=True)
                
                # Copy image
                dest_path = category_dir / image_filename
                shutil.copy2(source_path, dest_path)
        
        # Create dataset info
        dataset_info = {
            "total_images": len(subset_images),
            "train_images": len(train_images),
            "val_images": len(val_images),
            "test_images": len(test_images),
            "num_classes": len(unique_categories),
            "categories": [cat_id_to_name[cat_id] for cat_id in unique_categories]
        }
        
        with open(self.processed_dir / "dataset_info.json", 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"Dataset created successfully!")
        print(f"Total images: {len(subset_images)}")
        print(f"Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")
        print(f"Number of classes: {len(unique_categories)}")
        print(f"Dataset saved to: {self.processed_dir}")

def main():
    parser = argparse.ArgumentParser(description="Download and process COCO dataset subset")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--subset_size", type=int, default=10000, help="Number of images in subset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    seed_everything(args.seed)
    
    # Process dataset
    processor = COCOSubsetProcessor(args.data_dir, args.subset_size)
    
    print("Starting COCO dataset subset creation...")
    processor.download_dataset()
    processor.extract_dataset()
    processor.create_classification_dataset()
    
    print("Dataset processing complete!")

if __name__ == "__main__":
    main()
