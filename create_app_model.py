import keras
keras.config.enable_unsafe_deserialization()
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import ResNet50

def create_rgb_model():
    """Create a model that accepts RGB input directly (no Lambda layer)."""
    
    # RGB input - no conversion needed
    inputs = Input(shape=(224, 224, 3))
    
    # ResNet50 base model (expects RGB input)
    base_model = ResNet50(
        include_top=False,
        weights='imagenet',
        input_tensor=inputs
    )
    
    # Freeze base layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add the same custom layers as your trained model
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    return model

def extract_and_transfer_weights():
    """Extract weights from trained model and create app-ready version."""
    print("Creating Lambda-free model for your app...")
    
    try:
        # Load your trained model (this works for weight extraction)
        print("Loading trained model weights...")
        trained_model = keras.models.load_model('models/fine_tuned_model.keras')
        
        # Create new RGB model
        app_model = create_rgb_model()
        
        # Compile the model
        app_model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 'AUC']
        )
        
        # Transfer weights from compatible layers
        print("Transferring weights...")
        
        # Get layer mappings (skip Lambda layer)
        trained_layers = [l for l in trained_model.layers if 'lambda' not in l.name.lower()]
        
        transferred_count = 0
        for app_layer in app_model.layers:
            for trained_layer in trained_layers:
                # Match layers by name and weight shape
                if (app_layer.name == trained_layer.name and 
                    len(app_layer.get_weights()) > 0 and
                    len(trained_layer.get_weights()) > 0):
                    try:
                        # Verify weight shapes match
                        app_weights = app_layer.get_weights()
                        trained_weights = trained_layer.get_weights()
                        
                        if all(aw.shape == tw.shape for aw, tw in zip(app_weights, trained_weights)):
                            app_layer.set_weights(trained_weights)
                            print(f"✅ Transferred: {app_layer.name}")
                            transferred_count += 1
                        
                    except Exception as e:
                        print(f"⚠️ Skipped {app_layer.name}: {e}")
        
        # Save the app-ready model
        app_model.save('models/app_ready_model.keras')
        print(f"\n🎉 Success! Created app-ready model with {transferred_count} layers transferred")
        print("File saved: models/app_ready_model.keras")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        print("Trying alternative approach...")
        
        # Alternative: Create fresh model with ImageNet weights
        try:
            app_model = create_rgb_model()
            app_model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy', 'AUC']
            )
            
            app_model.save('models/app_ready_model.keras')
            print("✅ Created fresh model with ImageNet weights")
            print("Note: This model will need fine-tuning, but will work for testing")
            
            return True
            
        except Exception as e2:
            print(f"❌ Alternative approach also failed: {e2}")
            return False

if __name__ == "__main__":
    success = extract_and_transfer_weights()
    if success:
        print("\n📋 Next steps:")
        print("1. Update your app.py to use 'models/app_ready_model.keras'")
        print("2. Restart your Streamlit app")
        print("3. Test image upload - should work without Lambda layer errors!")
    else:
        print("\n❌ Unable to create app-ready model")
        print("Try using 'models/best_model.keras' instead in your app")
