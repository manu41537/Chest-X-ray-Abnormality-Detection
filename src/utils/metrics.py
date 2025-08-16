import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
import os

def evaluate_model(model, test_generator, threshold=0.5):
    """Evaluate model performance on a test dataset.
    
    Args:
        model: Trained Keras model
        test_generator: Data generator for test set
        threshold: Classification threshold for binary predictions
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Get predictions
    y_pred_prob = model.predict(test_generator)
    
    # Convert probabilities to binary predictions
    y_pred = (y_pred_prob > threshold).astype(int)
    
    # Get true labels
    y_true = np.concatenate([batch[1] for batch in test_generator])
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Return metrics as a dictionary
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'auc': float(roc_auc),
        'confusion_matrix': cm.tolist()
    }
    
    return metrics

def plot_metrics(metrics, output_dir):
    """Plot evaluation metrics and save the figures.
    
    Args:
        metrics: Dictionary with evaluation metrics
        output_dir: Directory to save the plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    classes = ['Normal', 'Abnormal']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    # Plot metrics as a bar chart
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
    values = [metrics[m] for m in metrics_to_plot]
    
    plt.figure(figsize=(10, 6))
    plt.bar(metrics_to_plot, values, color='skyblue')
    plt.ylim(0, 1.0)
    plt.ylabel('Score')
    plt.title('Model Performance Metrics')
    
    # Add values on top of bars
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics.png'))
    plt.close()

def find_optimal_threshold(y_true, y_pred_prob):
    """Find the optimal classification threshold that maximizes F1 score.
    
    Args:
        y_true: True binary labels
        y_pred_prob: Predicted probabilities
    
    Returns:
        Optimal threshold value
    """
    thresholds = np.arange(0.1, 0.9, 0.05)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_pred_prob > threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        f1_scores.append(f1)
    
    # Find threshold that maximizes F1 score
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    
    return optimal_threshold