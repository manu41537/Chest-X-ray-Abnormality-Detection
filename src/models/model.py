from tensorflow.keras.applications import ResNet50, MobileNetV2, VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input

def create_model(model_type='resnet50', input_shape=(224, 224, 1), num_classes=1):
    """Create a transfer learning model for chest X-ray classification.
    
    Args:
        model_type: Type of base model ('resnet50', 'mobilenet', 'vgg16')
        input_shape: Input shape of the images
        num_classes: Number of output classes (1 for binary classification)
    
    Returns:
        A Keras model
    """
    # Define input layer to handle grayscale images
    inputs = Input(shape=input_shape)
    
    # If using grayscale images with models expecting RGB, replicate the channel
    if input_shape[2] == 1 and model_type in ['resnet50', 'mobilenet', 'vgg16']:
        # Replicate the single channel to 3 channels
        from tensorflow.keras.layers import Concatenate, Lambda
        import tensorflow as tf
        x = Lambda(lambda x: tf.concat([x, x, x], axis=-1), 
          output_shape=(224, 224, 3))(inputs)
    else:
        x = inputs
    
    # Create base model with pre-trained weights, excluding top layers
    if model_type == 'resnet50':
        base_model = ResNet50(include_top=False, weights='imagenet', input_tensor=x)
    elif model_type == 'mobilenet':
        base_model = MobileNetV2(include_top=False, weights='imagenet', input_tensor=x)
    elif model_type == 'vgg16':
        base_model = VGG16(include_top=False, weights='imagenet', input_tensor=x)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom top layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    # Output layer
    if num_classes == 1:
        # Binary classification
        outputs = Dense(1, activation='sigmoid')(x)
    else:
        # Multi-class classification
        outputs = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=inputs, outputs=outputs)
    
    return model

def compile_model(model, learning_rate=0.001, num_classes=1):
    """Compile the model with appropriate loss function and metrics.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for the optimizer
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    from tensorflow.keras.optimizers import Adam
    
    # Set loss function based on number of classes
    if num_classes == 1:
        # Binary classification
        loss = 'binary_crossentropy'
        metrics = ['accuracy', 'AUC']
    else:
        # Multi-class classification
        loss = 'categorical_crossentropy'
        metrics = ['accuracy']
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics
    )
    
    return model

def unfreeze_layers(model, num_layers=10):
    """Unfreeze the last n layers of the base model for fine-tuning.
    
    Args:
        model: Keras model
        num_layers: Number of layers to unfreeze from the end
    
    Returns:
        Model with unfrozen layers
    """
    base_model = None  # Initialize base_model variable
    
    # Method 1: Find the base model within the full model
    for layer in model.layers:
        if hasattr(layer, 'layers') and len(layer.layers) > 50:  # Base models have many layers
            base_model = layer
            break
    
    # Method 2: If not found, look for layers with pre-trained model names
    if base_model is None:
        for layer in model.layers:
            if any(name in layer.name.lower() for name in ['resnet', 'mobilenet', 'vgg']):
                base_model = layer
                break
    
    # Method 3: If still not found, use the full model approach
    if base_model is None:
        print("Warning: Could not find base model. Unfreezing last layers of the full model.")
        # Unfreeze the last n layers of the full model
        total_layers = len(model.layers)
        layers_to_unfreeze = min(num_layers, total_layers)
        for layer in model.layers[-(layers_to_unfreeze):]:
            if hasattr(layer, 'trainable'):
                layer.trainable = True
    else:
        # Unfreeze the last n layers of the base model
        total_layers = len(base_model.layers)
        layers_to_unfreeze = min(num_layers, total_layers)
        print(f"Unfreezing last {layers_to_unfreeze} layers of {base_model.name}")
        
        for layer in base_model.layers[-(layers_to_unfreeze):]:
            if hasattr(layer, 'trainable'):
                layer.trainable = True
    
    return model
