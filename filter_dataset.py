# filter_dataset.py
# โค้ดสำหรับคัดกรองภาพที่เก็บมา ให้เหลือแต่ภาพที่คมชัดและหลากหลาย

import cv2
import os
import shutil
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# --- Settings ---
# โฟลเดอร์ที่เก็บภาพดิบ (จาก fast_capture.py)
raw_folder = 'dataset_raw' 
# โฟลเดอร์สำหรับเก็บภาพที่คัดกรองแล้ว
filtered_folder = 'dataset_filtered' 
# ค่าความคมชัดขั้นต่ำ (ปรับได้ตามความเหมาะสม)
SHARPNESS_THRESHOLD = 35.0 
# ขนาดภาพมาตรฐานสำหรับป้อนเข้าโมเดล
IMAGE_SIZE = 160
# -----------------

# --- Functions ---
def calculate_sharpness(image_path):
    """คำนวณค่าความคมชัดของภาพโดยใช้ Laplacian variance."""
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None: return 0.0
        # ถ้าภาพเล็กเกินไป อาจทำให้ค่าผิดพลาดได้
        if img.shape[0] < 32 or img.shape[1] < 32: return 0.0
        return cv2.Laplacian(img, cv2.CV_64F).var()
    except Exception as e:
        print(f"Error calculating sharpness for {image_path}: {e}")
        return 0.0

# --- Main Script ---
print("Starting dataset filtering process...")

# --- Initialization ---
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

# โหลดโมเดลสำหรับสร้าง Face Embedding
# โมเดลนี้จะแปลงภาพใบหน้าเป็นเวกเตอร์ 512 มิติ
resnet = InceptionResnetV1(pretrained='vggface2', device=device).eval()
# MTCNN สำหรับการ crop ใบหน้าให้ได้มาตรฐาน
mtcnn = MTCNN(image_size=IMAGE_SIZE, margin=0, min_face_size=20, device=device)

# --- User Input ---
# 1. เลือกโฟลเดอร์บุคคลที่ต้องการฟิลเตอร์
if not os.path.exists(raw_folder) or not os.listdir(raw_folder):
    print(f"Error: Raw data folder '{raw_folder}' not found or is empty.")
    exit()
person_name = input(f"1. Enter the person's name to filter (available: {', '.join(os.listdir(raw_folder))}): ")
person_raw_path = os.path.join(raw_folder, person_name)
if not os.path.exists(person_raw_path):
    print(f"Error: Folder for '{person_name}' not found in '{raw_folder}'.")
    exit()

# 2. รับจำนวนภาพสุดท้ายที่ต้องการ
while True:
    try:
        num_final_images = int(input("2. How many final images do you want to keep?: "))
        if num_final_images > 0:
            break
        else:
            print("Please enter a positive number.")
    except ValueError:
        print("Please enter numbers only!")

# --- Step 1: Filter by Sharpness and Create Embeddings ---
print("\nStep 1: Filtering blurry images and creating face embeddings...")
all_images = [os.path.join(person_raw_path, f) for f in os.listdir(person_raw_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
sharp_images_data = []

for img_path in tqdm(all_images, desc="Analyzing images"):
    sharpness = calculate_sharpness(img_path)
    if sharpness >= SHARPNESS_THRESHOLD:
        try:
            img = Image.open(img_path).convert('RGB')
            # ใช้ MTCNN เพื่อหาใบหน้าและ crop ให้อยู่ในขนาดมาตรฐาน (160x160)
            # นี่เป็นการทำให้แน่ใจว่าทุกภาพมีใบหน้าและอยู่ใน format เดียวกันก่อนสร้าง embedding
            face_tensor = mtcnn(img, save_path=None) 
            
            if face_tensor is not None:
                # สร้าง embedding จาก tensor ของใบหน้า
                with torch.no_grad():
                    embedding = resnet(face_tensor.unsqueeze(0).to(device))
                sharp_images_data.append({
                    'path': img_path,
                    'embedding': embedding.cpu().numpy().flatten()
                })
        except Exception as e:
            # บางภาพอาจมีปัญหาตอนเปิดหรือประมวลผล
            print(f"Could not process {img_path}: {e}")

print(f"Found {len(sharp_images_data)} sharp images (Threshold > {SHARPNESS_THRESHOLD}).")

if len(sharp_images_data) == 0:
    print("No sharp images found. Please try capturing again or lower the SHARPNESS_THRESHOLD.")
    exit()
    
if num_final_images > len(sharp_images_data):
    print(f"Warning: You asked for {num_final_images} images, but only {len(sharp_images_data)} sharp images are available. Using all sharp images.")
    num_final_images = len(sharp_images_data)

# --- Step 2: Select Diverse Images using Embeddings ---
print(f"\nStep 2: Selecting the {num_final_images} most diverse images...")

selected_images = []
# เริ่มต้นด้วยภาพแรกในลิสต์ (มักจะเป็นภาพที่คมชัดภาพหนึ่ง)
first_image_data = sharp_images_data.pop(0)
selected_images.append(first_image_data)

# สร้าง list ของ embeddings ที่ยังไม่ได้เลือก
remaining_embeddings = np.array([data['embedding'] for data in sharp_images_data])
remaining_images_data = sharp_images_data

pbar = tqdm(total=num_final_images, desc="Selecting diverse images")
pbar.update(1)

while len(selected_images) < num_final_images and len(remaining_images_data) > 0:
    selected_embeddings = np.array([data['embedding'] for data in selected_images])
    
    # คำนวณความคล้ายคลึง (cosine similarity) ระหว่างภาพที่ยังไม่ถูกเลือก กับภาพทั้งหมดที่ถูกเลือกไปแล้ว
    # shape: (num_remaining, num_selected)
    similarity_matrix = cosine_similarity(remaining_embeddings, selected_embeddings)
    
    # สำหรับแต่ละภาพที่ยังไม่ถูกเลือก, ให้หาความคล้ายคลึงที่ 'สูงสุด' กับภาพที่ถูกเลือกไปแล้ว
    # เราต้องการภาพที่ 'ไม่' คล้ายกับภาพที่เลือกไปแล้วมากที่สุด
    # ดังนั้นเราจะหาภาพที่มี max_similarity 'น้อยที่สุด'
    min_of_max_similarities = np.max(similarity_matrix, axis=1)
    
    # หา index ของภาพที่ "แตกต่าง" ที่สุด (มี max similarity น้อยที่สุด)
    most_diverse_idx = np.argmin(min_of_max_similarities)
    
    # เพิ่มภาพที่แตกต่างที่สุดเข้าไปในลิสต์ที่เลือกแล้ว
    selected_images.append(remaining_images_data[most_diverse_idx])
    pbar.update(1)
    
    # ลบภาพและ embedding ที่ถูกเลือกแล้วออกจากลิสต์ที่เหลือ
    remaining_embeddings = np.delete(remaining_embeddings, most_diverse_idx, axis=0)
    del remaining_images_data[most_diverse_idx]

pbar.close()

# --- Step 3: Save the Filtered Dataset ---
print("\nStep 3: Saving the final filtered dataset...")
person_filtered_path = os.path.join(filtered_folder, person_name)

# ลบโฟลเดอร์เก่า (ถ้ามี) แล้วสร้างใหม่
if os.path.exists(person_filtered_path):
    shutil.rmtree(person_filtered_path)
os.makedirs(person_filtered_path)

for i, data in enumerate(selected_images):
    source_path = data['path']
    destination_path = os.path.join(person_filtered_path, f"{person_name}_{i+1}.jpg")
    shutil.copyfile(source_path, destination_path)

print(f"\n✅ Done! Saved {len(selected_images)} filtered images to '{person_filtered_path}'")