"""
Data Preprocessing Module for COCO Image Classification

This module handles loading, cleaning, and splitting the COCO dataset subset
for image classification tasks.
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

def seed_everything(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

class COCOClassificationDataset(Dataset):
    """Custom Dataset for COCO Classification."""
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        target_transform: Optional[transforms.Compose] = None
    ):
        """
        Initialize COCO Classification Dataset.
        
        Args:
            data_dir: Path to the processed dataset directory
            split: Dataset split ('train', 'val', 'test')
            transform: Transform to apply to images
            target_transform: Transform to apply to labels
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        
        # Load label mappings
        self.load_label_mappings()
        
        # Load image paths and labels
        self.image_paths, self.labels = self._load_dataset()
        
        print(f"Loaded {len(self.image_paths)} images for {split} split")
        print(f"Number of classes: {len(self.class_names)}")
    
    def load_label_mappings(self):
        """Load label mappings from JSON files."""
        label_to_idx_path = self.data_dir / "label_to_idx.json"
        category_names_path = self.data_dir / "category_names.json"
        
        with open(label_to_idx_path, 'r') as f:
            self.label_to_idx = json.load(f)
        
        with open(category_names_path, 'r') as f:
            category_names = json.load(f)
        
        # Convert string keys to integers
        self.label_to_idx = {int(k): v for k, v in self.label_to_idx.items()}
        
        # Create class names list
        self.class_names = [category_names[str(cat_id)] for cat_id in sorted(self.label_to_idx.keys())]
        self.num_classes = len(self.class_names)
    
    def _load_dataset(self) -> Tuple[List[str], List[int]]:
        """Load image paths and labels for the specified split."""
        split_dir = self.data_dir / self.split
        image_paths = []
        labels = []
        
        # Iterate through category directories
        for category_dir in sorted(split_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            
            # Extract label from directory name (format: 000_category_name)
            label_str = category_dir.name.split('_')[0]
            label = int(label_str)
            
            # Get all images in this category
            for image_path in category_dir.glob("*.jpg"):
                image_paths.append(str(image_path))
                labels.append(label)
        
        return image_paths, labels
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get item by index."""
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image as fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        if self.target_transform:
            label = self.target_transform(label)
        
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution for the dataset."""
        class_counts = {}
        for label in self.labels:
            class_name = self.class_names[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts

def get_transforms(
    split: str = "train",
    image_size: int = 224,
    augmentation: bool = True
) -> transforms.Compose:
    """
    Get data transforms for the specified split.
    
    Args:
        split: Dataset split ('train', 'val', 'test')
        image_size: Target image size
        augmentation: Whether to apply data augmentation for training
    
    Returns:
        Compose transform
    """
    if split == "train" and augmentation:
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation/Test transforms without augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    return transform

def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    augmentation: bool = True,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Create data loaders for train, validation, and test sets.
    
    Args:
        data_dir: Path to the processed dataset directory
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        image_size: Target image size
        augmentation: Whether to apply data augmentation
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_names)
    """
    # Set seed for reproducibility
    seed_everything(seed)
    
    # Get transforms
    train_transform = get_transforms("train", image_size, augmentation)
    val_transform = get_transforms("val", image_size, False)
    test_transform = get_transforms("test", image_size, False)
    
    # Create datasets
    train_dataset = COCOClassificationDataset(
        data_dir, split="train", transform=train_transform
    )
    val_dataset = COCOClassificationDataset(
        data_dir, split="val", transform=val_transform
    )
    test_dataset = COCOClassificationDataset(
        data_dir, split="test", transform=test_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.class_names

def analyze_dataset(data_dir: str) -> Dict:
    """
    Analyze the dataset and return statistics.
    
    Args:
        data_dir: Path to the processed dataset directory
    
    Returns:
        Dictionary containing dataset statistics
    """
    data_dir = Path(data_dir)
    
    # Load dataset info
    info_path = data_dir / "dataset_info.json"
    if info_path.exists():
        with open(info_path, 'r') as f:
            dataset_info = json.load(f)
    else:
        dataset_info = {}
    
    # Create datasets for analysis
    train_dataset = COCOClassificationDataset(data_dir, split="train")
    val_dataset = COCOClassificationDataset(data_dir, split="val")
    test_dataset = COCOClassificationDataset(data_dir, split="test")
    
    # Get class distributions
    train_dist = train_dataset.get_class_distribution()
    val_dist = val_dataset.get_class_distribution()
    test_dist = test_dataset.get_class_distribution()
    
    # Calculate statistics
    stats = {
        "total_images": len(train_dataset) + len(val_dataset) + len(test_dataset),
        "train_images": len(train_dataset),
        "val_images": len(val_dataset),
        "test_images": len(test_dataset),
        "num_classes": train_dataset.num_classes,
        "class_names": train_dataset.class_names,
        "train_class_distribution": train_dist,
        "val_class_distribution": val_dist,
        "test_class_distribution": test_dist,
        "dataset_info": dataset_info
    }
    
    return stats

def print_dataset_stats(stats: Dict):
    """Print dataset statistics in a formatted way."""
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    print(f"Total images: {stats['total_images']}")
    print(f"Train images: {stats['train_images']}")
    print(f"Validation images: {stats['val_images']}")
    print(f"Test images: {stats['test_images']}")
    print(f"Number of classes: {stats['num_classes']}")
    
    print("\nClass Distribution (Train):")
    print("-" * 30)
    for class_name, count in sorted(stats['train_class_distribution'].items()):
        print(f"{class_name:20s}: {count:4d}")
    
    print(f"\nMost common class: {max(stats['train_class_distribution'], key=stats['train_class_distribution'].get)}")
    print(f"Least common class: {min(stats['train_class_distribution'], key=stats['train_class_distribution'].get)}")
    print("="*50)

if __name__ == "__main__":
    # Example usage
    data_dir = "../data/coco_classification"
    
    # Analyze dataset
    stats = analyze_dataset(data_dir)
    print_dataset_stats(stats)
    
    # Create data loaders
    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_dir, batch_size=32, num_workers=2
    )
    
    print(f"\nData loaders created successfully!")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
