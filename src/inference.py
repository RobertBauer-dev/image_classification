"""
Inference Module for COCO Image Classification

This module provides model inference capabilities for single images and batches,
with support for loading trained model checkpoints.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

class COCOImageClassifier:
    """Image classifier for COCO dataset classes."""
    
    def __init__(self, checkpoint_path: str, device: str = None, top_k: int = 5):
        """
        Initialize the image classifier.
        
        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to run inference on (auto-detected if None)
            top_k: Number of top predictions to return
        """
        self.checkpoint_path = checkpoint_path
        self.device = device or self._get_device()
        self.top_k = top_k
        
        # Model components
        self.model = None
        self.class_names = None
        self.transform = None
        self.config = None
        
        # Load model
        self._load_model()
        
        print(f"Classifier initialized on device: {self.device}")
        print(f"Model: {self.config['model']['name']}")
        print(f"Number of classes: {len(self.class_names)}")
        print(f"Top-K predictions: {self.top_k}")
    
    def _get_device(self) -> torch.device:
        """Get the best available device."""
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    
    def _load_model(self):
        """Load model from checkpoint."""
        print(f"Loading model from: {self.checkpoint_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.config = checkpoint['config']
        self.class_names = checkpoint['class_names']
        
        # Create model
        self.model = self._create_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Create transform
        self.transform = self._create_transform()
        
        print("Model loaded successfully!")
    
    def _create_model(self) -> nn.Module:
        """Create model architecture based on config."""
        model_name = self.config['model']['name']
        num_classes = len(self.class_names)
        
        if model_name == 'resnet18':
            model = models.resnet18(pretrained=False)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'resnet50':
            model = models.resnet50(pretrained=False)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=False)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif model_name == 'efficientnet_b3':
            model = models.efficientnet_b3(pretrained=False)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif model_name == 'densenet121':
            model = models.densenet121(pretrained=False)
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        return model
    
    def _create_transform(self) -> transforms.Compose:
        """Create image preprocessing transform."""
        image_size = self.config['data'].get('image_size', 224)
        
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return transform
    
    def preprocess_image(self, image: Union[str, Path, Image.Image]) -> torch.Tensor:
        """
        Preprocess a single image for inference.
        
        Args:
            image: Image path, PIL Image, or Path object
            
        Returns:
            Preprocessed image tensor
        """
        # Load image if path is provided
        if isinstance(image, (str, Path)):
            try:
                image = Image.open(image).convert('RGB')
            except Exception as e:
                raise ValueError(f"Error loading image from {image}: {e}")
        
        # Apply transforms
        image_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        
        return image_tensor.to(self.device)
    
    def predict_single(self, image: Union[str, Path, Image.Image]) -> List[Dict[str, Union[str, float]]]:
        """
        Predict class for a single image.
        
        Args:
            image: Image to classify
            
        Returns:
            List of top-k predictions with class names and probabilities
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            
            # Get top-k predictions
            top_probs, top_indices = torch.topk(probabilities, self.top_k, dim=1)
            
            # Convert to list of dictionaries
            predictions = []
            for i in range(self.top_k):
                class_idx = top_indices[0, i].item()
                class_name = self.class_names[class_idx]
                probability = top_probs[0, i].item()
                
                predictions.append({
                    'class_name': class_name,
                    'class_id': class_idx,
                    'probability': probability,
                    'confidence': f"{probability:.2%}"
                })
        
        return predictions
    
    def predict_batch(self, images: List[Union[str, Path, Image.Image]]) -> List[List[Dict[str, Union[str, float]]]]:
        """
        Predict classes for a batch of images.
        
        Args:
            images: List of images to classify
            
        Returns:
            List of predictions for each image
        """
        batch_predictions = []
        
        print(f"Processing batch of {len(images)} images...")
        
        for image in tqdm(images, desc="Predicting"):
            try:
                predictions = self.predict_single(image)
                batch_predictions.append(predictions)
            except Exception as e:
                print(f"Error processing image {image}: {e}")
                batch_predictions.append([])
        
        return batch_predictions
    
    def predict_from_directory(self, directory: str, extensions: List[str] = None) -> Dict[str, List[Dict[str, Union[str, float]]]]:
        """
        Predict classes for all images in a directory.
        
        Args:
            directory: Directory containing images
            extensions: List of allowed file extensions (default: common image formats)
            
        Returns:
            Dictionary mapping image paths to predictions
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        
        directory = Path(directory)
        image_paths = []
        
        # Find all image files
        for ext in extensions:
            image_paths.extend(directory.glob(f"**/*{ext}"))
            image_paths.extend(directory.glob(f"**/*{ext.upper()}"))
        
        if not image_paths:
            print(f"No images found in directory: {directory}")
            return {}
        
        print(f"Found {len(image_paths)} images in directory")
        
        # Predict for all images
        results = {}
        for image_path in tqdm(image_paths, desc="Processing directory"):
            try:
                predictions = self.predict_single(image_path)
                results[str(image_path)] = predictions
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results[str(image_path)] = []
        
        return results
    
    def get_class_names(self) -> List[str]:
        """Get list of class names."""
        return self.class_names.copy()
    
    def get_model_info(self) -> Dict[str, any]:
        """Get model information."""
        return {
            'model_name': self.config['model']['name'],
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
            'device': str(self.device),
            'checkpoint_path': self.checkpoint_path
        }
    
    def save_predictions(self, predictions: Dict[str, List[Dict[str, Union[str, float]]]], 
                        output_path: str):
        """
        Save predictions to JSON file.
        
        Args:
            predictions: Dictionary of predictions
            output_path: Path to save predictions
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        print(f"Predictions saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Run inference on COCO image classification model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, help="Path to single image for prediction")
    parser.add_argument("--directory", type=str, help="Directory containing images for batch prediction")
    parser.add_argument("--output", type=str, help="Path to save predictions (JSON file)")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top predictions to return")
    parser.add_argument("--device", type=str, help="Device to run inference on (auto-detected if not specified)")
    
    args = parser.parse_args()
    
    # Create classifier
    classifier = COCOImageClassifier(
        checkpoint_path=args.checkpoint,
        device=args.device,
        top_k=args.top_k
    )
    
    # Print model info
    model_info = classifier.get_model_info()
    print(f"\nModel Information:")
    print(f"Model: {model_info['model_name']}")
    print(f"Classes: {model_info['num_classes']}")
    print(f"Device: {model_info['device']}")
    
    # Run inference
    if args.image:
        # Single image prediction
        print(f"\nPredicting image: {args.image}")
        predictions = classifier.predict_single(args.image)
        
        print(f"\nTop {args.top_k} predictions:")
        for i, pred in enumerate(predictions, 1):
            print(f"{i}. {pred['class_name']}: {pred['confidence']}")
        
        # Save predictions if output specified
        if args.output:
            classifier.save_predictions({args.image: predictions}, args.output)
    
    elif args.directory:
        # Batch prediction from directory
        print(f"\nPredicting images in directory: {args.directory}")
        predictions = classifier.predict_from_directory(args.directory)
        
        print(f"\nProcessed {len(predictions)} images")
        
        # Show sample predictions
        sample_count = 0
        for image_path, preds in predictions.items():
            if preds and sample_count < 3:  # Show first 3 predictions
                print(f"\nSample prediction for {Path(image_path).name}:")
                for i, pred in enumerate(preds[:3], 1):
                    print(f"  {i}. {pred['class_name']}: {pred['confidence']}")
                sample_count += 1
        
        # Save predictions if output specified
        if args.output:
            classifier.save_predictions(predictions, args.output)
    
    else:
        print("Please specify either --image or --directory for inference")

if __name__ == "__main__":
    main()
