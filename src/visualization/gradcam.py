import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

class GradCAM:
    """Class for generating Grad-CAM visualizations."""
    
    def __init__(self, model, layer_name=None):
        """Initialize GradCAM with a model and target layer.
        
        Args:
            model: Trained Keras model
            layer_name: Name of the layer to use for Grad-CAM
                       If None, the last convolutional layer will be used
        """
        self.model = model
        
        # If layer_name is not specified, find the last convolutional layer
        if layer_name is None:
            for layer in reversed(model.layers):
                if 'conv' in layer.name:
                    layer_name = layer.name
                    break
        
        # Get the specified layer
        self.layer = model.get_layer(layer_name)
        
        # Create a model that maps the input to the output of the target layer and final output
        self.cam_model = tf.keras.Model(inputs=model.inputs,
                                       outputs=[self.layer.output, model.output])
    
    def compute_heatmap(self, img, class_idx=None, eps=1e-8):
        """Generate a Grad-CAM heatmap for the given image.
        
        Args:
            img: Input image (should be preprocessed)
            class_idx: Index of the class to generate heatmap for
                      If None, use the predicted class
            eps: Small value to avoid division by zero
        
        Returns:
            Heatmap as a numpy array
        """
        # Ensure img has batch dimension
        if len(img.shape) == 3:
            img = np.expand_dims(img, axis=0)
        
        # Record operations for automatic differentiation
        with tf.GradientTape() as tape:
            # Forward pass to get layer outputs and predictions
            conv_output, predictions = self.cam_model(img)
            
            # If class_idx is None, use the predicted class
            if class_idx is None:
                if predictions.shape[-1] == 1:  # Binary classification
                    class_idx = 0  # There's only one output node
                else:  # Multi-class
                    class_idx = tf.argmax(predictions[0])
            
            # Get the prediction for the specified class
            if predictions.shape[-1] == 1:  # Binary classification
                y_c = predictions[0]  # Use the single output directly
            else:  # Multi-class
                y_c = predictions[:, class_idx]
        
        # Compute gradients of the class output with respect to the conv layer output
        grads = tape.gradient(y_c, conv_output)
        
        # Get the first item in the batch (we only have one image)
        conv_output = conv_output[0]
        grads = grads[0]
        
        # Compute channel-wise weights by global average pooling the gradients
        weights = tf.reduce_mean(grads, axis=(0, 1))
        
        # Create a weighted combination of feature maps
        cam = tf.reduce_sum(tf.multiply(weights, conv_output), axis=-1)
        
        # Apply ReLU to focus on features that have a positive influence
        cam = tf.maximum(cam, 0)
        
        # Normalize the heatmap
        if tf.reduce_max(cam) > eps:
            cam = cam / tf.reduce_max(cam)
        
        # Convert to numpy array and resize to match input image size
        cam = cam.numpy()
        cam = cv2.resize(cam, (img.shape[2], img.shape[1]))
        
        return cam
    
    def overlay_heatmap(self, img, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """Overlay the heatmap on the original image.
        
        Args:
            img: Original image (should be preprocessed)
            heatmap: Grad-CAM heatmap
            alpha: Transparency factor for the heatmap
            colormap: OpenCV colormap to use
        
        Returns:
            Overlaid image as a numpy array
        """
        # Remove batch dimension if present
        if len(img.shape) == 4:
            img = img[0]
        
        # Convert heatmap to RGB
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), colormap)
        
        # If the image is grayscale, convert to RGB
        if img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        
        # Ensure image is in 0-255 range
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        
        # Overlay the heatmap on the image
        overlaid = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
        
        return overlaid

def visualize_gradcam(model, img, preprocess_func=None, layer_name=None, class_idx=None, alpha=0.5):
    """Generate and visualize Grad-CAM for an image.
    
    Args:
        model: Trained Keras model
        img: Input image (can be raw image before preprocessing)
        preprocess_func: Function to preprocess the image for the model
        layer_name: Name of the layer to use for Grad-CAM
        class_idx: Index of the class to generate heatmap for
        alpha: Transparency factor for the heatmap
    
    Returns:
        Tuple of (original image, heatmap, overlaid image)
    """
    # Preprocess the image if a preprocessing function is provided
    if preprocess_func is not None:
        processed_img = preprocess_func(img)
    else:
        processed_img = img.copy()
        # Basic preprocessing if no function is provided
        if len(processed_img.shape) == 2:  # If grayscale
            processed_img = np.expand_dims(processed_img, axis=-1)
        if processed_img.max() > 1.0:  # If not normalized
            processed_img = processed_img / 255.0
    
    # Initialize GradCAM
    gradcam = GradCAM(model, layer_name)
    
    # Generate heatmap
    heatmap = gradcam.compute_heatmap(processed_img, class_idx)
    
    # Overlay heatmap on original image
    overlaid = gradcam.overlay_heatmap(processed_img, heatmap, alpha)
    
    return processed_img, heatmap, overlaid

def plot_gradcam(original, heatmap, overlaid, prediction=None, probability=None, save_path=None):
    """Plot the original image, heatmap, and overlaid image.
    
    Args:
        original: Original image
        heatmap: Grad-CAM heatmap
        overlaid: Overlaid image
        prediction: Prediction label (optional)
        probability: Prediction probability (optional)
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(15, 5))
    
    # Plot original image
    plt.subplot(1, 3, 1)
    if len(original.shape) == 3 and original.shape[-1] == 1:
        plt.imshow(original[:, :, 0], cmap='gray')
    else:
        plt.imshow(original)
    plt.title('Original Image')
    plt.axis('off')
    
    # Plot heatmap
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap='jet')
    plt.title('Grad-CAM Heatmap')
    plt.axis('off')
    
    # Plot overlaid image
    plt.subplot(1, 3, 3)
    plt.imshow(overlaid)
    
    # Add prediction information if provided
    if prediction is not None and probability is not None:
        title = f'Prediction: {prediction} ({probability:.2f})'
    else:
        title = 'Overlaid Image'
    
    plt.title(title)
    plt.axis('off')
    
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if save_path is not None:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    
    plt.show()