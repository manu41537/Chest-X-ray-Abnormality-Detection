import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
import tensorflow as tf

# Add the project root to the path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import project modules
from src.data.dataset import ChestXrayDataset
from src.models.model import create_model, compile_model, unfreeze_layers
from src.utils.metrics import evaluate_model

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train chest X-ray classification model')
    
    parser.add_argument('--data_dir', type=str, default='data/organized',
                        help='Directory containing the dataset')
    parser.add_argument('--model_type', type=str, default='resnet50',
                        choices=['resnet50', 'mobilenet', 'vgg16'],
                        help='Type of base model to use')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Image size (both height and width)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs for initial training')
    parser.add_argument('--fine_tune_epochs', type=int, default=10,
                        help='Number of epochs for fine-tuning')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Initial learning rate')
    parser.add_argument('--fine_tune_lr', type=float, default=0.0001,
                        help='Learning rate for fine-tuning')
    parser.add_argument('--output_dir', type=str, default='models',
                        help='Directory to save the trained model')
    
    return parser.parse_args()

def plot_training_history(history, output_dir):
    """Plot training and validation metrics."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot accuracy
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    plt.close()

def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set up dataset
    img_size = (args.img_size, args.img_size)
    dataset = ChestXrayDataset(args.data_dir, img_size=img_size)
    train_gen, val_gen, test_gen = dataset.get_data_generators(batch_size=args.batch_size)
    
    # Create and compile the model
    model = create_model(
        model_type=args.model_type,
        input_shape=(args.img_size, args.img_size, 1),
        num_classes=1  # Binary classification
    )
    
    model = compile_model(model, learning_rate=args.learning_rate)
    
    # Print model summary
    model.summary()
    
    # Set up callbacks
    checkpoint_path = os.path.join(args.output_dir, 'best_model.keras')
    callbacks = [
        ModelCheckpoint(
            checkpoint_path, monitor='val_loss', save_best_only=True, 
            mode='min', verbose=1
        ),
        EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, 
            mode='min', verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, 
            min_lr=1e-6, mode='min', verbose=1
        ),
        TensorBoard(log_dir=os.path.join(args.output_dir, 'logs'))
    ]
    
    # Initial training phase
    print("\n--- Starting initial training phase ---")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    # Plot initial training results
    plot_training_history(history, args.output_dir)
    
    # Fine-tuning phase
    print("\n--- Starting fine-tuning phase ---")
    
    # Unfreeze some layers for fine-tuning
    model = unfreeze_layers(model, num_layers=10)
    
    # Recompile with lower learning rate
    model = compile_model(model, learning_rate=args.fine_tune_lr)
    
    # Update checkpoint path for fine-tuned model
    fine_tune_checkpoint_path = os.path.join(args.output_dir, 'fine_tuned_model.keras')
    callbacks[0] = ModelCheckpoint(
        fine_tune_checkpoint_path, monitor='val_loss', 
        save_best_only=True, mode='min', verbose=1
    )
    
    # Fine-tune the model
    fine_tune_history = model.fit(
        train_gen,
        epochs=args.fine_tune_epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    # Plot fine-tuning results
    plot_training_history(fine_tune_history, os.path.join(args.output_dir, 'fine_tune'))
    
    # Evaluate the model on the test set
    print("\n--- Evaluating model on test set ---")
    test_results = evaluate_model(model, test_gen)
    
    # Save the final model
    model.save(os.path.join(args.output_dir, 'final_model.keras'))
    
    print("\nTraining completed successfully!")
    print(f"Model saved to {args.output_dir}")
    print(f"Test results: {test_results}")

if __name__ == "__main__":
    main()