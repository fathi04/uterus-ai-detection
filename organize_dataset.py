import os
import shutil

# Your dataset path
base_path = 'dataset'

# Categories
categories = ['adeno_mri', 'endometrial_cancer_mri', 'fibriod_mri']

for category in categories:
    category_path = os.path.join(base_path, category)
    
    if not os.path.exists(category_path):
        continue
    
    # Find all subfolders
    for item in os.listdir(category_path):
        subfolder_path = os.path.join(category_path, item)
        
        if os.path.isdir(subfolder_path):
            # Move all images from subfolder to category folder
            for file in os.listdir(subfolder_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    src = os.path.join(subfolder_path, file)
                    dst = os.path.join(category_path, file)
                    
                    # Handle duplicate names
                    if os.path.exists(dst):
                        base, ext = os.path.splitext(file)
                        new_name = f"{base}_{item}{ext}"
                        dst = os.path.join(category_path, new_name)
                    
                    shutil.move(src, dst)
                    print(f"   Moved: {file} → {category}/")
            
            # Remove empty subfolder
            try:
                os.rmdir(subfolder_path)
                print(f"   Removed empty folder: {subfolder_path}")
            except:
                pass

print("\n✅ All images moved to main category folders!")