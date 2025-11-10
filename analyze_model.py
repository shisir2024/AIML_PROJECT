import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd

# Configuration
MODEL_PATH = 'model/driver_behavior_mobilenet_v2_finetuned.h5'
TEST_DATA_DIR = 'path/to/your/test/data'  # Update this path
IMG_SIZE = 224
class_names = ['other_activities', 'safe_driving', 'talking_phone', 'texting_phone', 'turning']

def load_and_preprocess_image(image_path):
    """Load and preprocess image for prediction"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return img

def evaluate_model_on_test_data():
    """Evaluate model on test dataset and generate graphs"""
    
    # Load model
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    # Placeholder for test data - Replace this with your actual test data loading
    # This is a template - you need to adapt it to your test data structure
    test_images = []
    test_labels = []
    
    # If you have organized test data in folders by class
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(TEST_DATA_DIR, class_name)
        if os.path.exists(class_dir):
            for img_file in os.listdir(class_dir)[:50]:  # Sample 50 images per class
                img_path = os.path.join(class_dir, img_file)
                img = load_and_preprocess_image(img_path)
                test_images.append(img)
                test_labels.append(class_idx)
    
    if not test_images:
        print("No test data found. Please update TEST_DATA_DIR path.")
        print("Generating sample analysis with random data for demonstration...")
        generate_sample_analysis(model)
        return
    
    # Convert to numpy arrays
    test_images = np.array(test_images)
    test_labels = np.array(test_labels)
    
    # Make predictions
    predictions = model.predict(test_images)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Generate analysis graphs
    generate_accuracy_analysis(test_labels, predicted_classes, predictions)

def generate_sample_analysis(model):
    """Generate sample analysis with random data for demonstration"""
    print("Generating sample analysis with synthetic data...")
    
    # Create synthetic test data for demonstration
    n_samples = 200
    n_classes = len(class_names)
    
    # Simulate predictions and true labels
    np.random.seed(42)
    true_labels = np.random.randint(0, n_classes, n_samples)
    predictions_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
    predicted_classes = np.argmax(predictions_proba, axis=1)
    
    # Make some predictions correct
    for i in range(n_samples):
        if np.random.random() > 0.3:  # 70% accuracy
            predicted_classes[i] = true_labels[i]
    
    generate_accuracy_analysis(true_labels, predicted_classes, predictions_proba)

def generate_accuracy_analysis(true_labels, predicted_classes, predictions_proba):
    """Generate comprehensive accuracy analysis graphs"""
    
    # Create results directory
    os.makedirs('model_analysis', exist_ok=True)
    
    # Calculate metrics
    accuracy = accuracy_score(true_labels, predicted_classes)
    class_report = classification_report(true_labels, predicted_classes, 
                                       target_names=class_names, output_dict=True)
    
    print(f"Overall Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predicted_classes, target_names=class_names))
    
    # Set style for better looking plots
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(true_labels, predicted_classes)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('model_analysis/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Accuracy per Class
    plt.figure(figsize=(12, 6))
    class_accuracies = []
    for i, class_name in enumerate(class_names):
        mask = true_labels == i
        if mask.sum() > 0:
            class_acc = (predicted_classes[mask] == i).mean()
        else:
            class_acc = 0
        class_accuracies.append(class_acc)
    
    bars = plt.bar(range(len(class_names)), class_accuracies, color='skyblue', edgecolor='navy')
    plt.title('Accuracy per Class', fontsize=16, fontweight='bold')
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.xticks(range(len(class_names)), [name.replace('_', ' ').title() for name in class_names], rotation=45)
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, class_accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_analysis/class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Prediction Confidence Distribution
    plt.figure(figsize=(12, 6))
    max_probs = np.max(predictions_proba, axis=1)
    
    plt.subplot(1, 2, 1)
    plt.hist(max_probs, bins=20, alpha=0.7, color='lightcoral', edgecolor='darkred')
    plt.title('Distribution of Prediction Confidence', fontsize=14)
    plt.xlabel('Maximum Probability')
    plt.ylabel('Frequency')
    
    plt.subplot(1, 2, 2)
    correct_mask = predicted_classes == true_labels
    plt.hist(max_probs[correct_mask], bins=20, alpha=0.7, label='Correct', color='lightgreen')
    plt.hist(max_probs[~correct_mask], bins=20, alpha=0.7, label='Incorrect', color='lightcoral')
    plt.title('Confidence: Correct vs Incorrect', fontsize=14)
    plt.xlabel('Maximum Probability')
    plt.ylabel('Frequency')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('model_analysis/confidence_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Overall Performance Metrics
    plt.figure(figsize=(10, 6))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    overall_metrics = [
        accuracy,
        class_report['weighted avg']['precision'],
        class_report['weighted avg']['recall'],
        class_report['weighted avg']['f1-score']
    ]
    
    bars = plt.bar(metrics, overall_metrics, color=['lightblue', 'lightgreen', 'lightcoral', 'lightyellow'])
    plt.title('Overall Model Performance Metrics', fontsize=16, fontweight='bold')
    plt.ylim(0, 1)
    
    # Add value labels
    for bar, value in zip(bars, overall_metrics):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_analysis/overall_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Class-wise Performance
    plt.figure(figsize=(14, 8))
    precision_scores = [class_report[class_name]['precision'] for class_name in class_names]
    recall_scores = [class_report[class_name]['recall'] for class_name in class_names]
    f1_scores = [class_report[class_name]['f1-score'] for class_name in class_names]
    
    x = np.arange(len(class_names))
    width = 0.25
    
    plt.bar(x - width, precision_scores, width, label='Precision', alpha=0.8)
    plt.bar(x, recall_scores, width, label='Recall', alpha=0.8)
    plt.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)
    
    plt.title('Class-wise Performance Metrics', fontsize=16, fontweight='bold')
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.xticks(x, [name.replace('_', ' ').title() for name in class_names], rotation=45)
    plt.legend()
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig('model_analysis/class_wise_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nAll graphs saved in 'model_analysis' folder!")
    print(f"Overall Model Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    evaluate_model_on_test_data()