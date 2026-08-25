import os
import numpy as np
from PIL import Image
import tensorflow as tf

print("=" * 60)
print("🧪 TESTING YOUR UTERUS AI MODEL")
print("=" * 60)

# Load model
print("\n📂 Loading model...")
try:
    model = tf.keras.models.load_model('uterus_disease_model.h5')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# Load class names
try:
    with open('class_labels.txt', 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    print(f"✅ Class names: {class_names}")
except:
    class_names = ['ADENOMYOSIS', 'ENDOMETRIAL_CANCER', 'UTERINE_FIBROID', 'NORMAL']
    print(f"⚠️ Using default class names")

print("\n" + "=" * 60)
print("🧪 TESTING ON DATASET")
print("=" * 60)

categories = {
    'adeno_mri': 'ADENOMYOSIS',
    'endometrial_cancer_mri': 'ENDOMETRIAL_CANCER',
    'fibriod_mri': 'UTERINE_FIBROID',
    'normal_uterus_MRI': 'NORMAL'
}

total = 0
correct = 0

for folder_name, expected_label in categories.items():
    folder_path = os.path.join('dataset', folder_name)
    
    if not os.path.exists(folder_path):
        print(f"\n⚠️ Folder not found: {folder_path}")
        continue
    
    images = [f for f in os.listdir(folder_path) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"\n📂 {folder_name} (Expected: {expected_label})")
    print("-" * 50)
    print(f"   Found {len(images)} images. Testing first 5...\n")
    
    test_images = images[:5] if len(images) > 5 else images
    
    for img_name in test_images:
        img_path = os.path.join(folder_path, img_name)
        
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            predictions = model.predict(img_array, verbose=0)[0]
            predicted_idx = np.argmax(predictions)
            predicted_label = class_names[predicted_idx]
            confidence = predictions[predicted_idx]
            
            is_correct = predicted_label == expected_label
            if is_correct:
                correct += 1
            total += 1
            
            status = "✅" if is_correct else "❌"
            
            print(f"   {status} {img_name}")
            print(f"      Expected: {expected_label}")
            print(f"      Predicted: {predicted_label}")
            print(f"      Confidence: {confidence:.2%}")
            
            print(f"      All probabilities:")
            for name, prob in zip(class_names, predictions):
                bar = "█" * int(prob * 30)
                print(f"         {name:20}: {prob:.2%} {bar}")
            print()
            
        except Exception as e:
            print(f"   ❌ Error processing {img_name}: {e}\n")

print("\n" + "=" * 60)
print("📊 SUMMARY")
print("=" * 60)
print(f"   Total images tested: {total}")
print(f"   Correct predictions: {correct}")
if total > 0:
    accuracy = correct / total
    print(f"   Accuracy: {accuracy:.2%}")
else:
    print("   No images tested!")
print("=" * 60)

print("\n🔍 Checking for bias...")
print("-" * 40)

sample_preds = []
for folder_name in categories.keys():
    folder_path = os.path.join('dataset', folder_name)
    if not os.path.exists(folder_path):
        continue
    
    images = [f for f in os.listdir(folder_path) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if images:
        img_path = os.path.join(folder_path, images[0])
        img = Image.open(img_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        pred = model.predict(img_array, verbose=0)[0]
        idx = np.argmax(pred)
        sample_preds.append(class_names[idx])
        print(f"   {folder_name}: {class_names[idx]}")

if len(set(sample_preds)) == 1:
    print("\n⚠️ WARNING: Model is predicting the same class for all images!")
    print("   This means the model needs more training data or better training.")
else:
    print("\n✅ Model is predicting different classes - Good sign!")

print("\n✅ Test complete!")