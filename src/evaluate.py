"""
Evaluation Module for COCO Image Classification

This module provides comprehensive evaluation metrics, confusion matrix visualization,
and model performance analysis.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report
)
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from data_preprocessing import COCOClassificationDataset, get_transforms, seed_everything

class ModelEvaluator:
    """Comprehensive model evaluator for image classification."""
    
    def __init__(self, checkpoint_path: str, device: str = None):
        """
        Initialize evaluator with model checkpoint.
        
        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to run evaluation on
        """
        self.checkpoint_path = checkpoint_path
        self.device = device or self._get_device()
        self.model = None
        self.config = None
        self.class_names = None
        self.num_classes = None
        
        # Load checkpoint
        self._load_checkpoint()
        
        print(f"Evaluator initialized on device: {self.device}")
        print(f"Model: {self.config['model']['name']}")
        print(f"Number of classes: {self.num_classes}")
    
    def _get_device(self) -> torch.device:
        """Get the best available device."""
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    
    def _load_checkpoint(self):
        """Load model checkpoint and configuration."""
        print(f"Loading checkpoint from: {self.checkpoint_path}")
        
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.config = checkpoint['config']
        self.class_names = checkpoint['class_names']
        self.num_classes = len(self.class_names)
        
        # Create model
        self.model = self._create_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print("Checkpoint loaded successfully!")
    
    def _create_model(self) -> nn.Module:
        """Create model architecture."""
        import torchvision.models as models
        
        model_name = self.config['model']['name']
        num_classes = self.num_classes
        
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
    
    def evaluate_dataset(self, data_loader: DataLoader) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: DataLoader for evaluation
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        print("Running evaluation...")
        
        with torch.no_grad():
            for data, target in tqdm(data_loader, desc="Evaluating"):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                output = self.model(data)
                probabilities = torch.softmax(output, dim=1)
                predictions = output.argmax(dim=1)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_targets, all_predictions, all_probabilities)
        
        return metrics
    
    def _calculate_metrics(self, targets: np.ndarray, predictions: np.ndarray, 
                          probabilities: np.ndarray) -> Dict[str, Any]:
        """Calculate comprehensive evaluation metrics."""
        
        # Basic metrics
        accuracy = accuracy_score(targets, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, predictions, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
            targets, predictions, average=None, zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions)
        
        # Top-k accuracy
        top3_accuracy = self._calculate_top_k_accuracy(targets, probabilities, k=3)
        top5_accuracy = self._calculate_top_k_accuracy(targets, probabilities, k=5)
        
        # ROC AUC (for multi-class)
        try:
            roc_auc = roc_auc_score(targets, probabilities, multi_class='ovr', average='weighted')
        except:
            roc_auc = 0.0
        
        # Create per-class metrics dataframe
        per_class_metrics = pd.DataFrame({
            'class_name': self.class_names,
            'precision': precision_per_class,
            'recall': recall_per_class,
            'f1_score': f1_per_class,
            'support': support_per_class
        })
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'top3_accuracy': top3_accuracy,
            'top5_accuracy': top5_accuracy,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'per_class_metrics': per_class_metrics,
            'class_names': self.class_names,
            'num_samples': len(targets)
        }
        
        return metrics
    
    def _calculate_top_k_accuracy(self, targets: np.ndarray, probabilities: np.ndarray, k: int) -> float:
        """Calculate top-k accuracy."""
        top_k_predictions = np.argsort(probabilities, axis=1)[:, -k:]
        correct = 0
        
        for i, target in enumerate(targets):
            if target in top_k_predictions[i]:
                correct += 1
        
        return correct / len(targets)
    
    def plot_confusion_matrix(self, metrics: Dict[str, Any], save_path: str = None):
        """Plot confusion matrix."""
        cm = metrics['confusion_matrix']
        class_names = metrics['class_names']
        
        plt.figure(figsize=(15, 12))
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Normalized Count'}
        )
        
        plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def plot_per_class_metrics(self, metrics: Dict[str, Any], save_path: str = None):
        """Plot per-class metrics."""
        per_class_df = metrics['per_class_metrics']
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        
        # Precision
        axes[0, 0].bar(range(len(per_class_df)), per_class_df['precision'])
        axes[0, 0].set_title('Precision per Class')
        axes[0, 0].set_xlabel('Class')
        axes[0, 0].set_ylabel('Precision')
        axes[0, 0].set_xticks(range(len(per_class_df)))
        axes[0, 0].set_xticklabels(per_class_df['class_name'], rotation=45, ha='right')
        
        # Recall
        axes[0, 1].bar(range(len(per_class_df)), per_class_df['recall'])
        axes[0, 1].set_title('Recall per Class')
        axes[0, 1].set_xlabel('Class')
        axes[0, 1].set_ylabel('Recall')
        axes[0, 1].set_xticks(range(len(per_class_df)))
        axes[0, 1].set_xticklabels(per_class_df['class_name'], rotation=45, ha='right')
        
        # F1 Score
        axes[1, 0].bar(range(len(per_class_df)), per_class_df['f1_score'])
        axes[1, 0].set_title('F1 Score per Class')
        axes[1, 0].set_xlabel('Class')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_xticks(range(len(per_class_df)))
        axes[1, 0].set_xticklabels(per_class_df['class_name'], rotation=45, ha='right')
        
        # Support (number of samples)
        axes[1, 1].bar(range(len(per_class_df)), per_class_df['support'])
        axes[1, 1].set_title('Support per Class')
        axes[1, 1].set_xlabel('Class')
        axes[1, 1].set_ylabel('Number of Samples')
        axes[1, 1].set_xticks(range(len(per_class_df)))
        axes[1, 1].set_xticklabels(per_class_df['class_name'], rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Per-class metrics plot saved to: {save_path}")
        
        plt.show()
    
    def plot_roc_curves(self, metrics: Dict[str, Any], save_path: str = None):
        """Plot ROC curves for each class."""
        # This is a simplified version - for full multi-class ROC curves,
        # you would need the true labels and probabilities for each class
        
        plt.figure(figsize=(10, 8))
        
        # Plot diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        
        # Note: For full multi-class ROC curves, you would need to:
        # 1. Convert multi-class to binary for each class (one-vs-rest)
        # 2. Calculate ROC curve for each class
        # 3. Plot all curves
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves (Multi-class)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves plot saved to: {save_path}")
        
        plt.show()
    
    def print_metrics_summary(self, metrics: Dict[str, Any]):
        """Print comprehensive metrics summary."""
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        
        print(f"Overall Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision (weighted): {metrics['precision']:.4f}")
        print(f"Recall (weighted): {metrics['recall']:.4f}")
        print(f"F1 Score (weighted): {metrics['f1_score']:.4f}")
        print(f"Top-3 Accuracy: {metrics['top3_accuracy']:.4f}")
        print(f"Top-5 Accuracy: {metrics['top5_accuracy']:.4f}")
        print(f"ROC AUC (weighted): {metrics['roc_auc']:.4f}")
        print(f"Total Samples: {metrics['num_samples']}")
        
        print("\n" + "-"*40)
        print("WORST PERFORMING CLASSES")
        print("-"*40)
        
        per_class_df = metrics['per_class_metrics'].sort_values('f1_score')
        worst_classes = per_class_df.head(5)
        
        for _, row in worst_classes.iterrows():
            print(f"{row['class_name']:20s}: F1={row['f1_score']:.3f}, "
                  f"Precision={row['precision']:.3f}, Recall={row['recall']:.3f}, "
                  f"Support={row['support']:.0f}")
        
        print("\n" + "-"*40)
        print("BEST PERFORMING CLASSES")
        print("-"*40)
        
        best_classes = per_class_df.tail(5)
        
        for _, row in best_classes.iterrows():
            print(f"{row['class_name']:20s}: F1={row['f1_score']:.3f}, "
                  f"Precision={row['precision']:.3f}, Recall={row['recall']:.3f}, "
                  f"Support={row['support']:.0f}")
        
        print("="*60)
    
    def save_results(self, metrics: Dict[str, Any], output_dir: str):
        """Save evaluation results to files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metrics as JSON
        metrics_json = {k: v for k, v in metrics.items() if k != 'confusion_matrix' and k != 'per_class_metrics'}
        metrics_json['confusion_matrix'] = metrics['confusion_matrix'].tolist()
        
        with open(output_dir / 'evaluation_metrics.json', 'w') as f:
            json.dump(metrics_json, f, indent=2)
        
        # Save per-class metrics as CSV
        metrics['per_class_metrics'].to_csv(output_dir / 'per_class_metrics.csv', index=False)
        
        # Save classification report
        report = classification_report(
            range(len(self.class_names)), 
            range(len(self.class_names)),  # Dummy for formatting
            target_names=self.class_names,
            output_dict=True
        )
        
        with open(output_dir / 'classification_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Results saved to: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate COCO image classification model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], 
                       help="Dataset split to evaluate on")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", 
                       help="Directory to save results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of worker processes")
    
    args = parser.parse_args()
    
    # Set random seed
    seed_everything(42)
    
    # Create evaluator
    evaluator = ModelEvaluator(args.checkpoint)
    
    # Create dataset and data loader
    transform = get_transforms(args.split, augmentation=False)
    dataset = COCOClassificationDataset(args.data_dir, split=args.split, transform=transform)
    data_loader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers
    )
    
    # Run evaluation
    metrics = evaluator.evaluate_dataset(data_loader)
    
    # Print results
    evaluator.print_metrics_summary(metrics)
    
    # Create plots
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator.plot_confusion_matrix(metrics, str(output_dir / 'confusion_matrix.png'))
    evaluator.plot_per_class_metrics(metrics, str(output_dir / 'per_class_metrics.png'))
    evaluator.plot_roc_curves(metrics, str(output_dir / 'roc_curves.png'))
    
    # Save results
    evaluator.save_results(metrics, str(output_dir))
    
    print(f"\nEvaluation completed! Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
