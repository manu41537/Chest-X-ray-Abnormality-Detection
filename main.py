import os
import argparse
import keras
keras.config.enable_unsafe_deserialization()
import subprocess

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Chest X-Ray Abnormality Detection')
    
    parser.add_argument('--action', type=str, required=True,
                        choices=['download_data', 'train', 'evaluate', 'run_app'],
                        help='Action to perform')
    
    parser.add_argument('--data_dir', type=str, default='data/organized',
                        help='Directory containing the dataset')
    
    parser.add_argument('--model_path', type=str, default='models/fine_tuned_model.keras',
                        help='Path to the trained model')
    
    return parser.parse_args()

def main():
    """Main function to run the project."""
    args = parse_args()
    
    if args.action == 'download_data':
        # Run the data download script
        subprocess.run(['python', 'src/data/download_data.py'])
    
    elif args.action == 'train':
        # Run the training script
        subprocess.run([
            'python', 'src/models/train_model.py',
            '--data_dir', args.data_dir
        ])
    
    elif args.action == 'evaluate':
        # Import necessary modules for evaluation
        from tensorflow.keras.models import load_model
        from src.data.dataset import ChestXrayDataset
        from src.utils.metrics import evaluate_model, plot_metrics
        
        # Load the model
        model = load_model(args.model_path)
        
        # Set up dataset
        dataset = ChestXrayDataset(args.data_dir)
        _, _, test_gen = dataset.get_data_generators(batch_size=32)
        
        # Evaluate the model
        metrics = evaluate_model(model, test_gen)
        
        # Plot and save metrics
        plot_metrics(metrics, 'evaluation_results')
        
        # Print metrics
        print("\nEvaluation Results:")
        for metric, value in metrics.items():
            if metric != 'confusion_matrix':
                print(f"{metric}: {value:.4f}")
    
    elif args.action == 'run_app':
        # Run the Streamlit app
        subprocess.run(['streamlit', 'run', 'src/web_app/app.py'])

if __name__ == "__main__":
    main()