# process_dataset_pytorch.py

import os
import cv2
import numpy as np
from tqdm import tqdm
import time
import torch
from facenet_pytorch import InceptionResnetV1 # << ใช้โมเดล Recognition ของ PyTorch
from PIL import Image

# --- การตั้งค่า ---
DATASET_PATH = 'dataset'
OUTPUT_EMBEDDINGS_PATH = 'models/faces-embeddings-pytorch.npz' # บันทึกเป็นชื่อใหม่เพื่อกันสับสน
REQUIRED_SIZE = (160, 160)
BATCH_SIZE = 32 # ประมวลผลทีละหลายภาพเพื่อความเร็วบน GPU

def main():
    # --- 1. ตั้งค่า Device และโหลดโมเดล ---
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Running on device: {device}')

    # โหลดโมเดล InceptionResnetV1 ที่เทรนด้วยชุดข้อมูล VGGFace2
    # .eval() คือการบอกโมเดลว่าเราจะใช้เพื่อ "ทำนาย" ไม่ใช่ "เทรน"
    resnet = InceptionResnetV1(pretrained='vggface2', device=device).eval()
    print("InceptionResnetV1 (FaceNet) model loaded successfully.")

    # --- 2. รวบรวมรายการไฟล์ภาพทั้งหมด ---
    all_image_paths = []
    all_labels = []

    print("\nScanning dataset folder...")
    if not os.path.isdir(DATASET_PATH):
        print(f"Error: Dataset directory '{DATASET_PATH}' not found.")
        return

    for person_name in sorted(os.listdir(DATASET_PATH)):
        person_folder = os.path.join(DATASET_PATH, person_name)
        if not os.path.isdir(person_folder):
            continue
        
        for image_name in os.listdir(person_folder):
            image_path = os.path.join(person_folder, image_name)
            all_image_paths.append(image_path)
            all_labels.append(person_name)
    
    if not all_image_paths:
        print("Error: No images found in the dataset folder.")
        return
        
    print(f"Found {len(all_image_paths)} total images for {len(np.unique(all_labels))} people.")

    # --- 3. ประมวลผลภาพและสกัด Embeddings (แบบ Batch) ---
    print("\nStarting face embedding extraction...")
    start_time = time.time()
    
    all_embeddings = []
    
    # ใช้ tqdm เพื่อแสดง progress bar
    for i in tqdm(range(0, len(all_image_paths), BATCH_SIZE), desc="Processing batches"):
        
        batch_paths = all_image_paths[i:i+BATCH_SIZE]
        batch_images = []

        for image_path in batch_paths:
            try:
                # อ่านภาพด้วย PIL และแปลงเป็น RGB (เผื่อเป็นภาพ Grayscale)
                img = Image.open(image_path).convert('RGB')
                # ปรับขนาดภาพ
                img_resized = img.resize(REQUIRED_SIZE)
                # แปลงเป็น NumPy array และปรับค่าสีให้อยู่ในช่วง [0, 1]
                img_np = np.array(img_resized, dtype=np.float32) / 255.0
                # สลับแกนสีจาก (H, W, C) เป็น (C, H, W) ที่ PyTorch ต้องการ
                img_tensor_ready = np.transpose(img_np, (2, 0, 1))
                batch_images.append(img_tensor_ready)
            except Exception as e:
                print(f"Warning: Could not process image {image_path}. Skipping. Error: {e}")
                continue
        
        if not batch_images:
            continue

        # แปลง list ของ numpy array เป็น PyTorch tensor
        batch_tensor = torch.from_numpy(np.array(batch_images)).to(device)
        
        # ปิดการคำนวณ Gradient เพื่อประหยัดหน่วยความจำและเพิ่มความเร็ว
        with torch.no_grad():
            # สกัด embeddings จาก batch
            embeddings = resnet(batch_tensor)
        
        # ย้ายผลลัพธ์กลับมาที่ CPU และแปลงเป็น NumPy array
        all_embeddings.extend(embeddings.cpu().numpy())

    # --- 4. แปลง list เป็น NumPy array และบันทึก ---
    if not all_embeddings:
        print("\nError: No embeddings were extracted. The dataset might be empty or images are corrupted.")
        return
        
    embeddings_np = np.asarray(all_embeddings)
    labels_np = np.asarray(all_labels)

    print("\nSaving embeddings and labels to file...")
    np.savez_compressed(OUTPUT_EMBEDDINGS_PATH, embeddings=embeddings_np, labels=labels_np)
    
    end_time = time.time()
    print("-" * 40)
    print("      Embedding Extraction Complete!      ")
    print("-" * 40)
    print(f"Total faces processed: {len(labels_np)}")
    print(f"Embeddings shape: {embeddings_np.shape}")
    print(f"Data saved to: {OUTPUT_EMBEDDINGS_PATH}")
    print(f"Total time taken: {end_time - start_time:.2f} seconds")
    print("\nYou are now ready for Step 3: Training the SVM model.")

if __name__ == '__main__':
    main()