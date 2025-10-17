"""
Streamlit Web Application for COCO Image Classification

A user-friendly web interface for uploading images and getting predictions
from the trained COCO image classification model.
"""

import streamlit as st
import os
import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from inference import COCOImageClassifier

# Page configuration
st.set_page_config(
    page_title="COCO Image Classification",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .prediction-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    .confidence-bar {
        height: 20px;
        background: linear-gradient(90deg, #ff6b6b, #feca57, #48dbfb, #ff9ff3, #54a0ff);
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_classifier(checkpoint_path: str):
    """Load the classifier model (cached for performance)."""
    try:
        classifier = COCOImageClassifier(checkpoint_path, top_k=5)
        return classifier
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def display_prediction_results(predictions):
    """Display prediction results in a visually appealing way."""
    if not predictions:
        st.warning("No predictions available")
        return
    
    st.markdown("### 🎯 Prediction Results")
    
    # Create confidence values and labels for visualization
    confidences = [pred['probability'] for pred in predictions]
    labels = [pred['class_name'] for pred in predictions]
    
    # Create horizontal bar chart
    fig = px.bar(
        x=confidences,
        y=labels,
        orientation='h',
        title="Top 5 Predictions",
        labels={'x': 'Confidence', 'y': 'Class'},
        color=confidences,
        color_continuous_scale='Viridis'
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        xaxis_title="Confidence Score",
        yaxis_title="Class Name",
        title_font_size=16
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Display individual predictions
    st.markdown("### 📊 Detailed Predictions")
    
    for i, pred in enumerate(predictions, 1):
        confidence_percent = pred['probability'] * 100
        
        # Create a colored card for each prediction
        color = "#ff6b6b" if i == 1 else "#feca57" if i == 2 else "#48dbfb"
        
        st.markdown(f"""
        <div class="prediction-card" style="border-left-color: {color};">
            <h4>#{i} {pred['class_name']}</h4>
            <p><strong>Confidence:</strong> {confidence_percent:.2f}%</p>
            <div class="confidence-bar" style="width: {confidence_percent}%; background: {color};"></div>
        </div>
        """, unsafe_allow_html=True)

def display_model_info(classifier):
    """Display model information in the sidebar."""
    if classifier:
        model_info = classifier.get_model_info()
        
        st.markdown("### 🤖 Model Information")
        st.info(f"""
        **Model:** {model_info['model_name']}  
        **Classes:** {model_info['num_classes']}  
        **Device:** {model_info['device']}  
        **Checkpoint:** {Path(model_info['checkpoint_path']).name}
        """)

def display_class_distribution(classifier):
    """Display class distribution if available."""
    if classifier:
        class_names = classifier.get_class_names()
        
        st.markdown("### 📈 Available Classes")
        
        # Show first 20 classes with option to expand
        if len(class_names) > 20:
            if st.checkbox("Show all classes"):
                display_classes = class_names
            else:
                display_classes = class_names[:20]
                st.info(f"Showing first 20 of {len(class_names)} classes. Check the box to show all.")
        else:
            display_classes = class_names
        
        # Create a grid layout for classes
        cols = st.columns(3)
        for i, class_name in enumerate(display_classes):
            with cols[i % 3]:
                st.markdown(f"• {class_name}")

def main():
    # Header
    st.markdown('<h1 class="main-header">🖼️ COCO Image Classification</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Model selection
        checkpoint_dir = Path("checkpoints")
        if checkpoint_dir.exists():
            checkpoint_files = list(checkpoint_dir.glob("*.pth"))
            if checkpoint_files:
                checkpoint_options = [str(f) for f in checkpoint_files]
                selected_checkpoint = st.selectbox(
                    "Select Model Checkpoint",
                    checkpoint_options,
                    index=0 if "best_checkpoint.pth" in checkpoint_options else 0
                )
            else:
                st.error("No checkpoint files found in checkpoints/ directory")
                st.stop()
        else:
            st.error("Checkpoints directory not found. Please train a model first.")
            st.stop()
        
        # Load classifier
        classifier = load_classifier(selected_checkpoint)
        
        if classifier:
            display_model_info(classifier)
            display_class_distribution(classifier)
    
    # Main content
    if not classifier:
        st.error("Failed to load classifier. Please check your checkpoint file.")
        st.stop()
    
    # Upload section
    st.markdown("## 📤 Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Upload an image to classify using the COCO model"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📷 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image info
            st.markdown(f"""
            **Image Info:**  
            Size: {image.size}  
            Mode: {image.mode}  
            Format: {uploaded_file.type}
            """)
        
        with col2:
            # Run prediction
            if st.button("🔍 Classify Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    try:
                        predictions = classifier.predict_single(image)
                        display_prediction_results(predictions)
                        
                        # Store predictions in session state for download
                        st.session_state.predictions = predictions
                        st.session_state.image_info = {
                            'filename': uploaded_file.name,
                            'size': image.size,
                            'mode': image.mode
                        }
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
    
    # Sample images section
    st.markdown("---")
    st.markdown("## 🖼️ Try Sample Images")
    
    # Check if sample images exist
    sample_dir = Path("data/sample_images")
    if sample_dir.exists():
        sample_images = list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.png"))
        
        if sample_images:
            st.markdown("Click on any sample image below to classify it:")
            
            # Display sample images in a grid
            cols = st.columns(3)
            for i, img_path in enumerate(sample_images[:6]):  # Show max 6 samples
                with cols[i % 3]:
                    if st.image(Image.open(img_path), caption=img_path.name, use_column_width=True):
                        # This is a workaround since st.image doesn't have click events
                        # In a real app, you might want to use a different approach
                        pass
            
            # Add a button to classify a random sample
            if st.button("🎲 Classify Random Sample"):
                import random
                random_image = random.choice(sample_images)
                image = Image.open(random_image)
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.image(image, caption=f"Random Sample: {random_image.name}", use_column_width=True)
                
                with col2:
                    with st.spinner("Classifying..."):
                        predictions = classifier.predict_single(image)
                        display_prediction_results(predictions)
        else:
            st.info("No sample images found in data/sample_images/ directory")
    else:
        st.info("Create a data/sample_images/ directory and add some test images to try the sample functionality")
    
    # Download results section
    if 'predictions' in st.session_state:
        st.markdown("---")
        st.markdown("## 💾 Download Results")
        
        # Create JSON results
        results = {
            'image_info': st.session_state.image_info,
            'predictions': st.session_state.predictions,
            'model_info': classifier.get_model_info()
        }
        
        import json
        results_json = json.dumps(results, indent=2)
        
        st.download_button(
            label="📥 Download Prediction Results (JSON)",
            data=results_json,
            file_name=f"prediction_results_{st.session_state.image_info['filename']}.json",
            mime="application/json"
        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🖼️ COCO Image Classification Web App</p>
        <p>Built with Streamlit and PyTorch</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
