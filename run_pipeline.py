#!/usr/bin/env python3
"""
Complete Pipeline Runner for COCO Image Classification

This script runs the complete pipeline from dataset download to web app deployment.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

def run_command(command: str, description: str):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stdout:
            print(f"STDOUT: {e.stdout}")
        if e.stderr:
            print(f"STDERR: {e.stderr}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Run complete COCO image classification pipeline")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training")
    parser.add_argument("--skip-eval", action="store_true", help="Skip model evaluation")
    parser.add_argument("--skip-app", action="store_true", help="Skip web app launch")
    parser.add_argument("--subset-size", type=int, default=10000, help="COCO subset size")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs (for quick demo)")
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Training config file")
    
    args = parser.parse_args()
    
    print("🚀 COCO Image Classification Pipeline")
    print("="*60)
    print("This script will run the complete pipeline:")
    print("1. Download and preprocess COCO dataset")
    print("2. Train image classification model")
    print("3. Evaluate model performance")
    print("4. Launch web application")
    print("="*60)
    
    # Check if we're in the right directory
    if not Path("requirements.txt").exists():
        print("❌ Error: requirements.txt not found. Please run this script from the project root.")
        sys.exit(1)
    
    # Step 1: Install dependencies (if needed)
    if not Path("venv").exists():
        print("\n🔧 Setting up virtual environment...")
        if not run_command("python -m venv venv", "Creating virtual environment"):
            sys.exit(1)
    
    # Activate virtual environment and install dependencies
    pip_cmd = "venv/bin/pip" if os.name != 'nt' else "venv\\Scripts\\pip"
    if not run_command(f"{pip_cmd} install -r requirements.txt", "Installing dependencies"):
        print("⚠️ Warning: Failed to install dependencies. Please install manually.")
    
    # Step 2: Download dataset
    if not args.skip_download:
        if not run_command(
            f"python data/download_coco_subset.py --subset_size {args.subset_size}",
            f"Downloading COCO dataset subset ({args.subset_size} images)"
        ):
            print("❌ Dataset download failed. Please check your internet connection and disk space.")
            sys.exit(1)
    else:
        print("\n⏭️ Skipping dataset download")
    
    # Step 3: Train model
    if not args.skip_train:
        # Create a temporary config with fewer epochs for demo
        if args.epochs != 10:
            print(f"\n🔧 Using custom epochs: {args.epochs}")
        
        if not run_command(
            f"python src/train.py --config {args.config}",
            "Training image classification model"
        ):
            print("❌ Model training failed. Please check the logs.")
            sys.exit(1)
    else:
        print("\n⏭️ Skipping model training")
    
    # Step 4: Evaluate model
    if not args.skip_eval:
        if not Path("checkpoints/best_checkpoint.pth").exists():
            print("⚠️ Warning: No best checkpoint found. Skipping evaluation.")
        else:
            if not run_command(
                "python src/evaluate.py --checkpoint checkpoints/best_checkpoint.pth --data_dir data/coco_classification --split test",
                "Evaluating model performance"
            ):
                print("⚠️ Warning: Model evaluation failed, but continuing...")
    else:
        print("\n⏭️ Skipping model evaluation")
    
    # Step 5: Launch web app
    if not args.skip_app:
        print("\n🌐 Launching web application...")
        print("The Streamlit app will open in your browser.")
        print("Press Ctrl+C to stop the app.")
        
        streamlit_cmd = "venv/bin/streamlit" if os.name != 'nt' else "venv\\Scripts\\streamlit"
        run_command(f"{streamlit_cmd} run app/app.py", "Starting Streamlit web app")
    else:
        print("\n⏭️ Skipping web app launch")
    
    print("\n🎉 Pipeline completed!")
    print("="*60)
    print("Next steps:")
    print("1. Check the results in the checkpoints/ and evaluation_results/ directories")
    print("2. Launch the web app manually: streamlit run app/app.py")
    print("3. Try inference on your own images: python src/inference.py --help")
    print("="*60)

if __name__ == "__main__":
    main()
