"""
Utility functions for the COCO Image Classification project

This module contains helper functions for common tasks like device detection,
logging setup, and file operations.
"""

import os
import sys
import json
import logging
import random
from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch
import numpy as np
import yaml

def seed_everything(seed: int = 42):
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    
    # Set environment variable for Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)

def get_device(device: Optional[str] = None) -> torch.device:
    """
    Get the best available device for computation.
    
    Args:
        device: Specific device to use ('mps', 'cuda', 'cpu') or None for auto-detection
    
    Returns:
        torch.device object
    """
    if device is not None:
        return torch.device(device)
    
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def setup_logging(log_file: str = "logs/training.log", level: str = "INFO"):
    """
    Setup logging configuration.
    
    Args:
        log_file: Path to log file
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    # Create logs directory if it doesn't exist
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)

def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_config(config: Dict[str, Any], config_path: Union[str, Path]):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)

def ensure_dir(directory: Union[str, Path]):
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        directory: Directory path
    """
    Path(directory).mkdir(parents=True, exist_ok=True)

def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }

def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable format.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"

def format_size(size_bytes: int) -> str:
    """
    Format size in bytes to human-readable format.
    
    Args:
        size_bytes: Size in bytes
    
    Returns:
        Formatted size string
    """
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f}{size_names[i]}"

def get_model_size(model: torch.nn.Module) -> str:
    """
    Get model size in human-readable format.
    
    Args:
        model: PyTorch model
    
    Returns:
        Model size string
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return format_size(size_all_mb * 1024**2)

def save_json(data: Dict[str, Any], file_path: Union[str, Path]):
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        file_path: Path to save file
    """
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load data from JSON file.
    
    Args:
        file_path: Path to JSON file
    
    Returns:
        Loaded data
    """
    with open(file_path, 'r') as f:
        return json.load(f)

def get_file_size(file_path: Union[str, Path]) -> str:
    """
    Get file size in human-readable format.
    
    Args:
        file_path: Path to file
    
    Returns:
        File size string
    """
    size_bytes = Path(file_path).stat().st_size
    return format_size(size_bytes)

def find_latest_checkpoint(checkpoint_dir: Union[str, Path]) -> Optional[Path]:
    """
    Find the latest checkpoint file in a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
    
    Returns:
        Path to latest checkpoint or None if not found
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None
    
    checkpoint_files = list(checkpoint_dir.glob("*.pth"))
    if not checkpoint_files:
        return None
    
    # Sort by modification time
    latest_checkpoint = max(checkpoint_files, key=lambda x: x.stat().st_mtime)
    return latest_checkpoint

def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration dictionary.
    
    Args:
        config: Configuration to validate
    
    Returns:
        True if valid, False otherwise
    """
    required_keys = ['model', 'data', 'training']
    
    for key in required_keys:
        if key not in config:
            print(f"Missing required configuration key: {key}")
            return False
    
    # Validate model config
    model_config = config['model']
    if 'name' not in model_config:
        print("Missing model name in configuration")
        return False
    
    # Validate data config
    data_config = config['data']
    required_data_keys = ['data_dir', 'batch_size']
    for key in required_data_keys:
        if key not in data_config:
            print(f"Missing required data configuration key: {key}")
            return False
    
    # Validate training config
    training_config = config['training']
    required_training_keys = ['epochs', 'optimizer']
    for key in required_training_keys:
        if key not in training_config:
            print(f"Missing required training configuration key: {key}")
            return False
    
    return True

def print_system_info():
    """Print system information for debugging."""
    print("System Information:")
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"CPU count: {os.cpu_count()}")
    print(f"Platform: {sys.platform}")

if __name__ == "__main__":
    # Test utility functions
    print_system_info()
    
    # Test device detection
    device = get_device()
    print(f"Recommended device: {device}")
    
    # Test seed setting
    seed_everything(42)
    print("Random seed set to 42")
