# COCO Image Classification Project

A complete end-to-end machine learning project for **Image Classification** using the **COCO dataset subset**. This project is optimized for **macOS (Apple Silicon M1)** with PyTorch and **MPS acceleration**.

## 🎯 Project Overview

This project provides a production-ready pipeline for:
- **Dataset Processing**: Download and preprocess COCO 2017 dataset subset (10,000 images)
- **Model Training**: Train state-of-the-art image classification models with MPS acceleration
- **Evaluation**: Comprehensive model evaluation with metrics and visualizations
- **Inference**: Deploy trained models for real-time image classification
- **Web Interface**: User-friendly Streamlit app for interactive predictions

## 📁 Project Structure

```
image_classification/
├── data/                          # Dataset and processing scripts
│   ├── download_coco_subset.py   # COCO dataset download and preprocessing
│   └── coco_classification/      # Processed dataset (created after download)
├── src/                          # Core ML code
│   ├── data_preprocessing.py     # Data loading, cleaning, and splitting
│   ├── train.py                 # Model training with MPS acceleration
│   ├── evaluate.py              # Model evaluation and metrics
│   └── inference.py             # Model inference and prediction
├── app/                         # Web application
│   └── app.py                  # Streamlit web interface
├── configs/                     # Configuration files
│   ├── train.yaml              # Training configuration
│   ├── model_configs.yaml      # Model-specific settings
│   └── data_config.yaml        # Data processing configuration
├── checkpoints/                 # Model checkpoints (created during training)
├── logs/                       # Training logs (created during training)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or download the project
cd image_classification

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Setup

```bash
# Download and preprocess COCO dataset subset (10,000 images, ~5-8 GB)
python data/download_coco_subset.py --subset_size 10000

# This will create:
# - data/coco/ (raw COCO data)
# - data/coco_classification/ (processed classification dataset)
```

### 3. Train a Model

```bash
# Train with default configuration (ResNet18)
python src/train.py --config configs/train.yaml

# Train with custom configuration
python src/train.py --config configs/train.yaml --resume checkpoints/latest_checkpoint.pth
```

### 4. Evaluate Model

```bash
# Evaluate on test set
python src/evaluate.py --checkpoint checkpoints/best_checkpoint.pth --data_dir data/coco_classification --split test

# Evaluate with custom output directory
python src/evaluate.py --checkpoint checkpoints/best_checkpoint.pth --data_dir data/coco_classification --output_dir evaluation_results
```

### 5. Run Inference

```bash
# Classify a single image
python src/inference.py --checkpoint checkpoints/best_checkpoint.pth --image path/to/image.jpg

# Classify all images in a directory
python src/inference.py --checkpoint checkpoints/best_checkpoint.pth --directory path/to/images/ --output results.json
```

### 6. Launch Web App

```bash
# Start Streamlit web interface
streamlit run app/app.py

# The app will be available at http://localhost:8501
```

## 🔧 Configuration

### Model Selection

Edit `configs/train.yaml` to change the model:

```yaml
model:
  name: "resnet18"  # Options: resnet18, resnet50, efficientnet_b0, efficientnet_b3, densenet121
  pretrained: true
```

### Training Parameters

```yaml
training:
  epochs: 50
  optimizer:
    name: "adam"  # Options: adam, adamw, sgd
    lr: 0.001
  scheduler:
    name: "cosine"  # Options: step, cosine
```

### Data Configuration

```yaml
data:
  batch_size: 32
  image_size: 224
  augmentation: true
```

## 📊 Supported Models

| Model | Parameters | Memory Usage | Speed | Accuracy |
|-------|------------|--------------|-------|----------|
| ResNet18 | 11M | Low | Fast | Good |
| ResNet50 | 25M | Medium | Medium | Better |
| EfficientNet-B0 | 5M | Low | Fast | Good |
| EfficientNet-B3 | 12M | Medium | Medium | Better |
| DenseNet121 | 8M | Medium | Medium | Good |

## 🖥️ Apple Silicon Optimization

This project is optimized for Apple Silicon (M1/M2) Macs:

- **MPS Acceleration**: Automatic detection and use of Metal Performance Shaders
- **Memory Efficiency**: Optimized batch sizes for M1/M2 memory constraints
- **Fast Training**: Leverages Apple's neural engine capabilities

The training script automatically detects and uses the best available device:
1. MPS (Apple Silicon)
2. CUDA (NVIDIA GPUs)
3. CPU (fallback)

## 📈 Training Features

- **Progress Tracking**: Real-time training progress with tqdm
- **Checkpoint Saving**: Automatic saving of best and latest models
- **Early Stopping**: Prevents overfitting with configurable patience
- **Learning Rate Scheduling**: Cosine annealing and step scheduling
- **Data Augmentation**: Comprehensive augmentation pipeline
- **Weights & Biases**: Optional experiment tracking (requires API key)

## 🔍 Evaluation Metrics

The evaluation module provides:

- **Accuracy**: Overall and top-k accuracy
- **Precision, Recall, F1**: Per-class and weighted averages
- **Confusion Matrix**: Visual confusion matrix with normalization
- **ROC Curves**: Multi-class ROC analysis
- **Per-Class Analysis**: Detailed performance breakdown

## 🌐 Web Interface Features

The Streamlit app includes:

- **Image Upload**: Drag-and-drop image classification
- **Real-time Predictions**: Instant results with confidence scores
- **Visual Results**: Interactive charts and confidence bars
- **Model Information**: Display model architecture and statistics
- **Sample Images**: Try pre-loaded sample images
- **Results Download**: Export predictions as JSON

## 📋 Dataset Information

### COCO Dataset Subset
- **Total Images**: 10,000 (configurable)
- **Classes**: 80 COCO categories
- **Splits**: 70% train, 20% validation, 10% test
- **Format**: ImageNet-style classification format
- **Size**: ~5-8 GB total download

### Sample Classes
- person, car, dog, cat, bird
- airplane, bus, train, boat, motorcycle
- bottle, cup, bowl, banana, apple
- chair, couch, bed, dining table
- laptop, mouse, keyboard, cell phone
- And 60+ more categories...

## 🛠️ Advanced Usage

### Custom Dataset

To use your own dataset:

1. Organize images in folders by class:
```
data/custom_dataset/
├── train/
│   ├── class1/
│   ├── class2/
│   └── ...
├── val/
└── test/
```

2. Update `configs/data_config.yaml` with your dataset path
3. Run training with your custom configuration

### Hyperparameter Tuning

Experiment with different configurations:

```bash
# Try different models
python src/train.py --config configs/train.yaml  # Edit model name in config

# Try different learning rates
python src/train.py --config configs/train.yaml  # Edit lr in config

# Resume training from checkpoint
python src/train.py --config configs/train.yaml --resume checkpoints/latest_checkpoint.pth
```

### Batch Inference

```bash
# Process entire directories
python src/inference.py \
    --checkpoint checkpoints/best_checkpoint.pth \
    --directory data/test_images/ \
    --output batch_predictions.json \
    --top_k 3
```

## 🔧 Troubleshooting

### Common Issues

1. **MPS not available**: Ensure you're using PyTorch 2.0+ on macOS
2. **Memory errors**: Reduce batch size in config
3. **Dataset download fails**: Check internet connection and disk space
4. **Import errors**: Ensure all dependencies are installed

### Performance Tips

1. **Apple Silicon**: Use MPS for best performance
2. **Memory**: Adjust batch size based on available RAM
3. **Data Loading**: Increase `num_workers` for faster data loading
4. **Augmentation**: Disable for faster training if needed

## 📚 Dependencies

### Core Dependencies
- **PyTorch 2.0+**: Deep learning framework with MPS support
- **Torchvision**: Computer vision utilities
- **NumPy, Pandas**: Data processing
- **Scikit-learn**: Machine learning utilities
- **Matplotlib, Seaborn**: Visualization
- **Streamlit**: Web interface
- **Pillow**: Image processing

### Optional Dependencies
- **Weights & Biases**: Experiment tracking
- **OpenCV**: Advanced image processing
- **Plotly**: Interactive visualizations

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **COCO Dataset**: Microsoft COCO dataset team
- **PyTorch**: Facebook AI Research
- **Streamlit**: Streamlit team
- **Apple**: For MPS acceleration support

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the configuration files
3. Open an issue on GitHub
4. Check PyTorch and Streamlit documentation

---

**Happy Training! 🚀**

*Built with ❤️ for the ML community*
