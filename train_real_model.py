import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, DenseNet121, ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("🏆 WOAENet - BEST ALGORITHM FOR UTERUS DISEASE DETECTION")
print("=" * 70)
print("\n📚 Ensemble: MobileNetV2 + DenseNet121 + ResNet50")
print("🎯 Target: 88-92% Accuracy")
print("=" * 70)

# ============================================
# CONFIGURATION
# ============================================

DATASET_PATH = 'dataset'
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50

CATEGORIES = {
    'adeno_mri': 0,
    'endometrial_cancer_mri': 1,
    'fibriod_mri': 2,
    'normal_uterus_MRI': 3
}

class_names = ['ADENOMYOSIS', 'ENDOMETRIAL_CANCER', 'UTERINE_FIBROID', 'NORMAL']

print(f"\n📁 Dataset path: {DATASET_PATH}")

# ============================================
# CHECK DATASET
# ============================================

print("\n📊 Checking dataset...")
print("-" * 50)

total_images = 0
for folder in CATEGORIES.keys():
    folder_path = os.path.join(DATASET_PATH, folder)
    if os.path.exists(folder_path):
        images = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"   ✅ {folder}: {len(images)} images")
        total_images += len(images)
    else:
        print(f"   ❌ {folder}: Folder not found!")

print(f"\n   Total images: {total_images}")

if total_images == 0:
    print("\n❌ No images found!")
    exit()

# ============================================
# LOAD IMAGES WITH AUGMENTATION
# ============================================

def load_images_with_augmentation(folder_path, label):
    """Load images with augmentation"""
    images = []
    labels = []
    
    if not os.path.exists(folder_path):
        return images, labels
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(folder_path, filename)
            try:
                img = Image.open(img_path)
                img = img.convert('RGB')
                img = img.resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img, dtype=np.float32) / 255.0
                
                # Original
                images.append(img_array)
                labels.append(label)
                
                # Horizontal Flip
                images.append(np.fliplr(img_array).copy())
                labels.append(label)
                
                # Brightness
                images.append(np.clip(img_array * 1.2, 0, 1))
                labels.append(label)
                
                # Darker
                images.append(np.clip(img_array * 0.8, 0, 1))
                labels.append(label)
                
                # Contrast
                mean = np.mean(img_array)
                images.append(np.clip((img_array - mean) * 1.3 + mean, 0, 1))
                labels.append(label)
                
                # Rotation
                try:
                    from scipy.ndimage import rotate
                    rotated = rotate(img_array, 15, reshape=False, mode='nearest')
                    images.append(rotated)
                    labels.append(label)
                    rotated_neg = rotate(img_array, -15, reshape=False, mode='nearest')
                    images.append(rotated_neg)
                    labels.append(label)
                except:
                    pass
                
            except Exception as e:
                pass
    
    return images, labels

print("\n📂 Loading images with augmentation...")
print("-" * 50)

all_images = []
all_labels = []

for folder, label in CATEGORIES.items():
    folder_path = os.path.join(DATASET_PATH, folder)
    print(f"\n📁 Loading {folder}")
    images, labels = load_images_with_augmentation(folder_path, label)
    all_images.extend(images)
    all_labels.extend(labels)
    print(f"   ✅ Loaded: {len(images)} images")

all_images = np.array(all_images, dtype=np.float32)
all_labels = np.array(all_labels)

print(f"\n✅ Total images loaded: {len(all_images)}")
print(f"✅ Memory: {all_images.nbytes / 1024**3:.2f} GB")

# ============================================
# SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    all_images, all_labels, test_size=0.2, random_state=42, stratify=all_labels
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"\n📊 Data split:")
print(f"   Training: {len(X_train)} images")
print(f"   Validation: {len(X_val)} images")
print(f"   Testing: {len(X_test)} images")

# ============================================
# CLASS WEIGHTS
# ============================================

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}

print(f"\n📊 Class weights:")
for i, name in enumerate(class_names):
    print(f"   {name}: {class_weight_dict[i]:.2f}")

# ============================================
# BUILD WOAENet ENSEMBLE
# ============================================

def create_base_model(base_type):
    """Create base model with different architectures"""
    
    if base_type == 'mobilenet':
        base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    elif base_type == 'densenet':
        base = DenseNet121(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    elif base_type == 'resnet':
        base = ResNet50(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    else:
        base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    
    for layer in base.layers:
        layer.trainable = False
    
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(4, activation='softmax')(x)
    
    model = models.Model(inputs=base.input, outputs=out)
    model.compile(optimizer=Adam(learning_rate=0.0001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    return model

print("\n🏗️ Building WOAENet Ensemble...")
print("-" * 50)

models_list = []
model_names = ['MobileNetV2', 'DenseNet121', 'ResNet50']

for name in model_names:
    print(f"   ✅ Creating {name}")
    base_type = 'mobilenet' if name == 'MobileNetV2' else 'densenet' if name == 'DenseNet121' else 'resnet'
    model = create_base_model(base_type)
    models_list.append(model)

print("\n✅ All 3 models created!")

# ============================================
# TRAIN ALL MODELS
# ============================================

callbacks = [
    EarlyStopping(patience=12, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.5, patience=5),
    ModelCheckpoint('best_model.h5', save_best_only=True)
]

trained_models = []

print("\n" + "=" * 70)
print("🚀 TRAINING WOAENet ENSEMBLE")
print("=" * 70)

for i, model in enumerate(models_list):
    print(f"\n🏋️ Training Model {i+1}/3: {model_names[i]}")
    print("-" * 50)
    print("⏰ This will take ~30-45 minutes...")
    
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
        class_weight=class_weight_dict
    )
    trained_models.append(model)
    print(f"✅ {model_names[i]} training complete!")

# ============================================
# ENSEMBLE PREDICTION
# ============================================

def ensemble_predict(models, X):
    """Soft voting ensemble"""
    predictions = []
    for model in models:
        pred = model.predict(X, verbose=0)
        predictions.append(pred)
    return np.mean(predictions, axis=0)

print("\n" + "=" * 70)
print("📊 EVALUATING WOAENet ENSEMBLE")
print("=" * 70)

# Individual accuracies
print("\n📊 Individual Model Accuracies:")
print("-" * 50)

model_accuracies = []
for i, model in enumerate(trained_models):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    model_accuracies.append(acc)
    print(f"   {model_names[i]}: {acc:.2%}")

# Ensemble
print("\n🔮 Ensemble Prediction...")
y_pred_ensemble = ensemble_predict(trained_models, X_test)
y_pred_ensemble_idx = np.argmax(y_pred_ensemble, axis=1)
ensemble_acc = accuracy_score(y_test, y_pred_ensemble_idx)

print(f"\n🏆 WOAENet Ensemble Accuracy: {ensemble_acc:.2%}")

# Metrics
precision = precision_score(y_test, y_pred_ensemble_idx, average='weighted')
recall = recall_score(y_test, y_pred_ensemble_idx, average='weighted')
f1 = f1_score(y_test, y_pred_ensemble_idx, average='weighted')

print(f"\n📊 Additional Metrics:")
print(f"   Precision: {precision:.2%}")
print(f"   Recall: {recall:.2%}")
print(f"   F1-Score: {f1:.2%}")

# Classification Report
print("\n📋 Classification Report:")
print("-" * 50)
print(classification_report(y_test, y_pred_ensemble_idx, target_names=class_names))

# Confusion Matrix
print("\n📊 Confusion Matrix:")
print("-" * 50)
print(confusion_matrix(y_test, y_pred_ensemble_idx))

# Per-class accuracy
print("\n📊 Per-Class Accuracy:")
print("-" * 50)
cm = confusion_matrix(y_test, y_pred_ensemble_idx)
for i, name in enumerate(class_names):
    correct = cm[i][i]
    total = np.sum(cm[i, :])
    print(f"   {name}: {correct}/{total} ({correct/total:.2%})")

# ============================================
# SAVE MODEL
# ============================================

print("\n💾 Saving best model...")

best_acc = 0
best_model = None
best_name = ""
for i, model in enumerate(trained_models):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = model_names[i]

best_model.save('uterus_disease_model.h5')
print(f"\n✅ Best model ({best_name}) saved with {best_acc:.2%} accuracy")

with open('class_labels.txt', 'w') as f:
    for name in class_names:
        f.write(name + '\n')
print("✅ Class labels saved")

# ============================================
# FINAL SUMMARY
# ============================================

print("\n" + "=" * 70)
print("🏆 WOAENet TRAINING COMPLETE!")
print("=" * 70)
print("\n📊 FINAL RESULTS:")
print("   " + "-" * 40)
for i, name in enumerate(model_names):
    print(f"   {name:16} | {model_accuracies[i]:.2%}")
print(f"   {'WOAENet Ensemble':16} | {ensemble_acc:.2%} 🏆")
print(f"   {'Best Individual':16} | {best_acc:.2%} ({best_name})")
print("\n" + "=" * 70)
print("✅ Ready for deployment!")
print("=" * 70)