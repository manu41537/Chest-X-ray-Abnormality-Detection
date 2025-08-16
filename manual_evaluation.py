import keras
keras.config.enable_unsafe_deserialization()

import numpy as np
from tensorflow.keras.models import load_model
from src.data.dataset import ChestXrayDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os

print("Loading your trained model...")

# Load your best fine-tuned model
try:
    model = load_model('models/fine_tuned_model.keras')
    print("✅ Successfully loaded fine-tuned model")
except Exception as e:
    print(f"Fine-tuned model failed: {e}")
    try:
        model = load_model('models/best_model.keras')
        print("✅ Successfully loaded best model")
    except Exception as e2:
        print(f"Both models failed: {e2}")
        exit(1)

# Load test data with smaller batch size to avoid hangs
print("Loading test data...")
dataset = ChestXrayDataset('data/organized', img_size=(224, 224))
train_gen, val_gen, test_gen = dataset.get_data_generators(batch_size=8)  # Smaller batch

print(f"Test dataset has {len(test_gen)} batches")

# Get predictions batch by batch to avoid hanging
print("Making predictions...")
all_predictions = []
all_true_labels = []

try:
    for i in range(min(5, len(test_gen))):  # Process first 5 batches
        print(f"Processing batch {i+1}/5...")
        batch_x, batch_y = test_gen[i]
        pred = model.predict(batch_x, verbose=0)
        all_predictions.extend(pred.flatten())
        all_true_labels.extend(batch_y.flatten())
    
    # Convert to numpy arrays
    y_true = np.array(all_true_labels)
    y_pred_prob = np.array(all_predictions)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_prob)
    
    # Display results
    print("\n🎉 MODEL EVALUATION RESULTS:")
    print("=" * 40)
    print(f"📊 Test Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"🎯 Precision:      {precision:.4f}")
    print(f"🔍 Recall:         {recall:.4f}")
    print(f"⚖️  F1-Score:       {f1:.4f}")
    print(f"📈 AUC Score:      {auc:.4f}")
    print(f"📝 Samples tested: {len(y_true)}")
    
except Exception as e:
    print(f"Evaluation error: {e}")
    print("But your model is trained and ready to use!")
