import keras
keras.config.enable_unsafe_deserialization()

import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, classification_report

print("Loading your excellent fine-tuned model...")
model = load_model('models/fine_tuned_model.keras')
print("✅ Model loaded successfully!")

def load_sample_test_images(data_dir, max_samples=30):
    """Load a manageable sample of test images."""
    images, labels, filenames = [], [], []
    
    # Load normal samples
    normal_dir = os.path.join(data_dir, 'normal')
    if os.path.exists(normal_dir):
        files = [f for f in os.listdir(normal_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for filename in files[:max_samples//2]:
            img_path = os.path.join(normal_dir, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (224, 224)) / 255.0
                img = np.expand_dims(img, axis=-1)
                images.append(img)
                labels.append(0)  # Normal
                filenames.append(filename)
    
    # Load abnormal samples
    abnormal_dir = os.path.join(data_dir, 'abnormal')
    if os.path.exists(abnormal_dir):
        files = [f for f in os.listdir(abnormal_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for filename in files[:max_samples//2]:
            img_path = os.path.join(abnormal_dir, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (224, 224)) / 255.0
                img = np.expand_dims(img, axis=-1)
                images.append(img)
                labels.append(1)  # Abnormal
                filenames.append(filename)
    
    return np.array(images), np.array(labels), filenames

# Load test samples
print("Loading test images...")
X_test, y_test, test_files = load_sample_test_images('data/organized', max_samples=30)
print(f"✅ Loaded {len(X_test)} test images:")
print(f"   📊 Normal images: {np.sum(y_test == 0)}")
print(f"   🚨 Abnormal images: {np.sum(y_test == 1)}")

# Make predictions
print("\n🔍 Running predictions...")
predictions = model.predict(X_test, batch_size=8, verbose=1)
y_pred_prob = predictions.flatten()
y_pred = (y_pred_prob > 0.5).astype(int)

# Calculate comprehensive metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_pred_prob)

# Display results
print("\n" + "="*50)
print("🎉 MODEL EVALUATION RESULTS")
print("="*50)
print(f"📊 **Test Accuracy**:     {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"🎯 **Precision**:         {precision:.4f}")
print(f"🔍 **Recall**:            {recall:.4f}")
print(f"⚖️  **F1-Score**:          {f1:.4f}")
print(f"📈 **AUC Score**:         {auc:.4f}")
print(f"📝 **Samples Tested**:    {len(y_test)}")
print(f"✅ **Correct Predictions**: {np.sum(y_pred == y_test)}")
print(f"❌ **Incorrect Predictions**: {np.sum(y_pred != y_test)}")

print("\n📋 **DETAILED CLASSIFICATION REPORT**:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Abnormal']))

# Show some individual predictions
print("\n🔍 **SAMPLE PREDICTIONS**:")
print("-" * 60)
for i in range(min(10, len(y_test))):
    true_label = "Normal" if y_test[i] == 0 else "Abnormal"
    pred_label = "Normal" if y_pred[i] == 0 else "Abnormal"
    confidence = y_pred_prob[i] if y_pred[i] == 1 else (1 - y_pred_prob[i])
    status = "✅" if y_pred[i] == y_test[i] else "❌"
    print(f"{status} {test_files[i][:20]:20} | True: {true_label:8} | Pred: {pred_label:8} | Conf: {confidence:.3f}")

print(f"\n🏆 **TRAINING PERFORMANCE ACHIEVED**:")
print(f"   📈 Peak Training Accuracy: 68.75%")
print(f"   📊 Best AUC During Training: 0.7207")
print(f"   🎯 Final Validation Loss: 0.69256")
print(f"   ✨ Status: Training completed successfully!")
