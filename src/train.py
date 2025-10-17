"""
Training Module for COCO Image Classification

This module handles model training with MPS acceleration, checkpoint saving,
and comprehensive logging.
"""

import os
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
import torchvision.models as models
from tqdm import tqdm
import numpy as np
from datetime import datetime
import wandb
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from data_preprocessing import create_dataloaders, seed_everything

class ImageClassificationTrainer:
    """Trainer class for image classification models."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize trainer with configuration.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = self._get_device()
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.class_names = None
        
        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
        # Setup directories
        self.checkpoint_dir = Path(config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize wandb if API key is available
        self.use_wandb = self._setup_wandb()
        
        print(f"Training on device: {self.device}")
        print(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def _get_device(self) -> torch.device:
        """Get the best available device (MPS for Apple Silicon, CUDA, or CPU)."""
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    
    def _setup_wandb(self) -> bool:
        """Setup Weights & Biases logging if API key is available."""
        wandb_key = os.getenv('WANDB_API_KEY')
        if wandb_key and self.config['training'].get('use_wandb', False):
            wandb.login(key=wandb_key)
            wandb.init(
                project=self.config['training'].get('wandb_project', 'coco-classification'),
                config=self.config,
                name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            return True
        return False
    
    def _create_model(self) -> nn.Module:
        """Create and initialize the model."""
        model_name = self.config['model']['name']
        num_classes = self.config['data']['num_classes']
        pretrained = self.config['model'].get('pretrained', True)
        
        print(f"Creating model: {model_name}")
        print(f"Number of classes: {num_classes}")
        print(f"Using pretrained weights: {pretrained}")
        
        if model_name == 'resnet18':
            model = models.resnet18(pretrained=pretrained)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=pretrained)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif model_name == 'efficientnet_b3':
            model = models.efficientnet_b3(pretrained=pretrained)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif model_name == 'densenet121':
            model = models.densenet121(pretrained=pretrained)
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        return model.to(self.device)
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer."""
        optimizer_name = self.config['training']['optimizer']['name']
        lr = self.config['training']['optimizer']['lr']
        weight_decay = self.config['training']['optimizer'].get('weight_decay', 1e-4)
        
        if optimizer_name == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'adamw':
            optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'sgd':
            momentum = self.config['training']['optimizer'].get('momentum', 0.9)
            optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        
        return optimizer
    
    def _create_scheduler(self) -> Optional[Any]:
        """Create learning rate scheduler."""
        scheduler_config = self.config['training'].get('scheduler', {})
        scheduler_name = scheduler_config.get('name', None)
        
        if scheduler_name == 'step':
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            return StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_name == 'cosine':
            T_max = scheduler_config.get('T_max', self.config['training']['epochs'])
            return CosineAnnealingLR(self.optimizer, T_max=T_max)
        else:
            return None
    
    def _create_criterion(self) -> nn.Module:
        """Create loss criterion."""
        criterion_name = self.config['training'].get('criterion', 'crossentropy')
        
        if criterion_name == 'crossentropy':
            return nn.CrossEntropyLoss()
        elif criterion_name == 'focal':
            # Simple focal loss implementation
            class FocalLoss(nn.Module):
                def __init__(self, alpha=1, gamma=2):
                    super().__init__()
                    self.alpha = alpha
                    self.gamma = gamma
                
                def forward(self, inputs, targets):
                    ce_loss = nn.CrossEntropyLoss()(inputs, targets)
                    pt = torch.exp(-ce_loss)
                    focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
                    return focal_loss
            return FocalLoss()
        else:
            raise ValueError(f"Unsupported criterion: {criterion_name}")
    
    def setup_training(self):
        """Setup model, optimizer, scheduler, and data loaders."""
        # Set random seed
        seed_everything(self.config['training']['seed'])
        
        # Create data loaders
        self.train_loader, self.val_loader, self.test_loader, self.class_names = create_dataloaders(
            data_dir=self.config['data']['data_dir'],
            batch_size=self.config['data']['batch_size'],
            num_workers=self.config['data']['num_workers'],
            image_size=self.config['data']['image_size'],
            augmentation=self.config['data']['augmentation'],
            seed=self.config['training']['seed']
        )
        
        # Update config with actual number of classes
        self.config['data']['num_classes'] = len(self.class_names)
        
        # Create model
        self.model = self._create_model()
        
        # Create optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Create criterion
        self.criterion = self._create_criterion()
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Log model info to wandb
        if self.use_wandb:
            wandb.watch(self.model)
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}/{self.config['training']['epochs']}")
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            predictions = output.argmax(dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss/(batch_idx+1):.4f}'
            })
            
            # Log to wandb
            if self.use_wandb and batch_idx % 100 == 0:
                wandb.log({
                    'train/batch_loss': loss.item(),
                    'train/learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='weighted'
        )
        
        self.train_losses.append(avg_loss)
        
        return avg_loss, accuracy, precision, recall, f1
    
    def validate_epoch(self) -> tuple:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in tqdm(self.val_loader, desc="Validation"):
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                predictions = output.argmax(dim=1)
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='weighted'
        )
        
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        
        return avg_loss, accuracy, precision, recall, f1
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'config': self.config,
            'class_names': self.class_names,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }
        
        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_checkpoint_path = self.checkpoint_dir / 'best_checkpoint.pth'
            torch.save(checkpoint, best_checkpoint_path)
            print(f"New best model saved with validation accuracy: {self.best_val_acc:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        self.config = checkpoint['config']
        self.class_names = checkpoint['class_names']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.val_accuracies = checkpoint['val_accuracies']
        
        print(f"Checkpoint loaded from epoch {self.current_epoch}")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
    
    def train(self):
        """Main training loop."""
        print("Starting training...")
        
        for epoch in range(self.current_epoch, self.config['training']['epochs']):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_acc, train_prec, train_rec, train_f1 = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_prec, val_rec, val_f1 = self.validate_epoch()
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Check if best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            
            # Save checkpoint
            self.save_checkpoint(is_best)
            
            # Print epoch results
            print(f"\nEpoch {epoch+1}/{self.config['training']['epochs']}")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"Best Val Acc: {self.best_val_acc:.4f}")
            
            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train/loss': train_loss,
                    'train/accuracy': train_acc,
                    'train/precision': train_prec,
                    'train/recall': train_rec,
                    'train/f1': train_f1,
                    'val/loss': val_loss,
                    'val/accuracy': val_acc,
                    'val/precision': val_prec,
                    'val/recall': val_rec,
                    'val/f1': val_f1,
                    'val/best_accuracy': self.best_val_acc,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
            
            # Early stopping
            if self.config['training'].get('early_stopping', {}).get('enabled', False):
                patience = self.config['training']['early_stopping']['patience']
                if len(self.val_accuracies) > patience:
                    recent_accs = self.val_accuracies[-patience:]
                    if all(acc <= self.best_val_acc for acc in recent_accs):
                        print(f"Early stopping triggered after {patience} epochs without improvement")
                        break
        
        print("Training completed!")
        if self.use_wandb:
            wandb.finish()

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description="Train COCO image classification model")
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create trainer
    trainer = ImageClassificationTrainer(config)
    
    # Setup training
    trainer.setup_training()
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
