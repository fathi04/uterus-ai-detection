import os
import numpy as np
from PIL import Image
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

print("=" * 60)
print("📊 CONFUSION MATRIX ANALYSIS")
print("=" * 60)

# ============================================
# LOAD MODEL
# ============================================

print("\n📂 Loading model...")

try:
    model = tf.keras.models.load_model('uterus_disease_model.h5')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# ============================================
# LOAD CLASS NAMES
# ============================================

try:
    with open('class_labels.txt', 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    print(f"✅ Class names: {class_names}")
except:
    class_names = ['ADENOMYOSIS', 'ENDOMETRIAL_CANCER', 'UTERINE_FIBROID', 'NORMAL']
    print(f"⚠️ Using default class names: {class_names}")

# ============================================
# TEST ON ALL IMAGES
# ============================================

print("\n🧪 Testing all images...")
print("-" * 40)

categories = {
    0: 'adeno_mri',
    1: 'endometrial_cancer_mri',
    2: 'fibriod_mri',
    3: 'normal_uterus_MRI'
}

y_true = []
y_pred = []
image_names = []
category_names = []

for label, folder_name in categories.items():
    folder_path = os.path.join('dataset', folder_name)
    
    if not os.path.exists(folder_path):
        print(f"   ⚠️ Folder not found: {folder_path}")
        continue
    
    images = [f for f in os.listdir(folder_path) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"\n   📁 Testing {folder_name} ({len(images)} images)")
    
    for img_name in images:
        img_path = os.path.join(folder_path, img_name)
        
        try:
            # Load and preprocess
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Predict
            pred = model.predict(img_array, verbose=0)[0]
            predicted_class = np.argmax(pred)
            
            y_true.append(label)
            y_pred.append(predicted_class)
            image_names.append(img_name)
            category_names.append(folder_name)
            
        except Exception as e:
            print(f"      ❌ Error processing {img_name}: {e}")

# ============================================
# CREATE CONFUSION MATRIX
# ============================================

print("\n" + "=" * 60)
print("📊 CONFUSION MATRIX")
print("=" * 60)

# Calculate confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Print as table
print("\n📋 Confusion Matrix (Numbers):")
print("-" * 50)
print("                  Predicted")
print("                  " + "  ".join([f"{name[:8]:>8}" for name in class_names]))
print("Actual")
for i, name in enumerate(class_names):
    row = f"{name[:8]:>8}  " + "  ".join([f"{cm[i][j]:>8}" for j in range(len(class_names))])
    print(row)

# ============================================
# CLASSIFICATION REPORT
# ============================================

print("\n" + "=" * 60)
print("📊 CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# ============================================
# CREATE VISUALIZATION
# ============================================

print("\n📈 Creating confusion matrix visualization...")

# Create figure
plt.figure(figsize=(10, 8))

# Create heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, 
            yticklabels=class_names,
            square=True,
            cbar_kws={'shrink': 0.8})

plt.title('Confusion Matrix - Uterus Disease Detection', fontsize=16, fontweight='bold')
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)

# Save the plot
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✅ Confusion matrix saved as 'confusion_matrix.png'")

# ============================================
# FIND MISCLASSIFIED IMAGES
# ============================================

print("\n" + "=" * 60)
print("🔍 MISCLASSIFIED IMAGES")
print("=" * 60)

misclassified = []
for i in range(len(y_true)):
    if y_true[i] != y_pred[i]:
        misclassified.append({
            'image': image_names[i],
            'category': category_names[i],
            'true': class_names[y_true[i]],
            'predicted': class_names[y_pred[i]]
        })

print(f"\nTotal misclassified: {len(misclassified)} out of {len(y_true)} images")

if misclassified:
    print("\n📋 List of misclassified images:")
    print("-" * 60)
    for item in misclassified[:20]:  # Show first 20
        print(f"   {item['image']}")
        print(f"      Actual: {item['true']} → Predicted: {item['predicted']}")
        print(f"      Category: {item['category']}")
        print()
else:
    print("✅ No misclassified images found!")

# ============================================
# SUMMARY
# ============================================

print("\n" + "=" * 60)
print("📊 SUMMARY")
print("=" * 60)

total = len(y_true)
correct = sum(1 for i in range(total) if y_true[i] == y_pred[i])
accuracy = correct / total if total > 0 else 0

print(f"   Total images tested: {total}")
print(f"   Correct predictions: {correct}")
print(f"   Accuracy: {accuracy:.2%}")

# Per-class accuracy
print("\n   Per-class accuracy:")
for i, name in enumerate(class_names):
    class_correct = sum(1 for j in range(total) if y_true[j] == i and y_pred[j] == i)
    class_total = sum(1 for j in range(total) if y_true[j] == i)
    if class_total > 0:
        print(f"      {name}: {class_correct}/{class_total} ({class_correct/class_total:.2%})")
    else:
        print(f"      {name}: No samples")

print("\n" + "=" * 60)
print("✅ Analysis complete!")
print("📊 Confusion matrix saved as 'confusion_matrix.png'")
print("=" * 60)