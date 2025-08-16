import streamlit as st
import numpy as np
import cv2
import os
import tensorflow as tf
from PIL import Image
import sys

# Add the project root to the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Set page configuration
st.set_page_config(page_title="Chest X-Ray Abnormality Detection", layout="wide")

@st.cache_resource
def load_model(model_path):
    """Load the trained model."""
    import keras
    keras.config.enable_unsafe_deserialization()
    return tf.keras.models.load_model(model_path)

def preprocess_image(img, target_size=(224, 224)):
    """Preprocess the image for model prediction with RGB conversion."""
    # Convert to grayscale if RGB
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Resize to target size
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values
    img = img / 255.0
    
    # Convert grayscale to RGB (bypass Lambda layer)
    if len(img.shape) == 2:
        # Stack grayscale channel 3 times to create RGB
        img_rgb = np.stack([img, img, img], axis=-1)
    else:
        img_rgb = img
    
    # Add batch dimension
    img_rgb = np.expand_dims(img_rgb, axis=0)
    
    return img_rgb


def get_prediction(model, img):
    """Get model prediction for an image."""
    # Preprocess the image
    processed_img = preprocess_image(img)
    
    # Get prediction
    pred = model.predict(processed_img)[0][0]
    
    # Convert to label and probability
    label = "Abnormal" if pred > 0.5 else "Normal"
    probability = float(pred) if label == "Abnormal" else 1 - float(pred)
    
    return label, probability, processed_img

def main():
    """Main function for the Streamlit app."""
    st.title("🏥 Chest X-Ray Abnormality Detection")
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    # Model selection
    model_path = st.sidebar.selectbox(
        "Select Model",
        ["models/app_ready_model.keras", "models/fine_tuned_model.keras", "models/best_model.keras"],
        index=0
    )
    
    # Load the model with better error handling
    try:
        import keras
        keras.config.enable_unsafe_deserialization()
        model = load_model(model_path)
        st.sidebar.success(f"✅ Model loaded: {os.path.basename(model_path)}")
        st.sidebar.info(f"Input shape: {model.input_shape}")
    except Exception as e:
        st.sidebar.error(f"❌ Model loading failed!")
        st.sidebar.error(f"Error: {str(e)}")
        st.sidebar.write(f"Attempted path: {model_path}")
        st.sidebar.write(f"File exists: {os.path.exists(model_path)}")
        model = None
    
    # File uploader
    st.subheader("📤 Upload a Chest X-Ray Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    # Process uploaded image
    if uploaded_file is not None:
        # Display the image
        image = np.array(Image.open(uploaded_file))
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Make prediction if model is loaded
        if model is not None:
            st.write("🤖 **Model Status:** Ready for analysis")
            
            with st.spinner("🔍 Analyzing image..."):
                try:
                    label, probability, processed_img = get_prediction(model, image)
                    
                    # Display results
                    st.subheader("🎯 Analysis Results")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Classification", label)
                    with col2:
                        st.metric("Confidence", f"{probability:.1%}")
                    
                    # Progress bar
                    st.progress(probability)
                    
                    # Result summary
                    if label == "Abnormal":
                        st.error(f"⚠️ **ABNORMAL DETECTED** - {probability:.1%} confidence")
                        st.warning("⚕️ Please consult with a medical professional for proper diagnosis.")
                    else:
                        st.success(f"✅ **NORMAL** - {probability:.1%} confidence")
                        st.info("No abnormalities detected in this analysis.")
                    
                    # Debug info
                    raw_pred = model.predict(processed_img)[0][0]
                    st.write(f"Debug - Raw prediction: {raw_pred:.4f}")
                    
                except Exception as pred_error:
                    st.error(f"❌ Prediction failed: {str(pred_error)}")
                    st.exception(pred_error)
                    
        else:
            st.error("🚨 **Cannot analyze image - Model not loaded**")
            st.info("Check the sidebar for model loading errors.")
    
    # Sidebar info
    st.sidebar.subheader("ℹ️ About")
    st.sidebar.info(
        "This app uses AI to detect abnormalities in chest X-rays. "
        "Upload an X-ray image to get an analysis."
    )
    
    st.sidebar.subheader("📋 Instructions")
    st.sidebar.markdown(
        "1. Upload a chest X-ray image\n"
        "2. Wait for the analysis to complete\n"
        "3. Review the classification result\n"
        "4. Consult medical professionals for diagnosis"
    )

if __name__ == "__main__":
    main()
