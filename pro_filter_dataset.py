# pro_filter_dataset.py
# โค้ดสำหรับคัดกรองภาพขั้นสูง โดยใช้ภาพอ้างอิงเพื่อควบคุมคุณภาพ
# และใช้วิธีเปรียบเทียบ Embedding เพื่อสร้างความหลากหลาย

import cv2
import os
import shutil
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import time

# --- Settings ---
RAW_FOLDER = 'dataset_raw' 
FILTERED_FOLDER = 'dataset_filtered' 
IMAGE_SIZE = 160

# --- Quality Gate Settings ---
NUM_REFERENCE_IMAGES = 10         # จำนวนภาพอ้างอิงที่ต้องการให้ผู้ใช้ถ่าย
SHARPNESS_THRESHOLD = 45.0        # ค่าความคมชัดขั้นต่ำ
IDENTITY_SIMILARITY_THRESHOLD = 0.85 # ค่าความคล้ายกับภาพอ้างอิงขั้นต่ำ (0.0-1.0)
                                  # ค่าสูง = ต้องเหมือนภาพอ้างอิงมาก, ค่าต่ำ = ยืดหยุ่นมากขึ้น

# --- Functions ---
def calculate_sharpness(image):
    """คำนวณค่าความคมชัดของภาพ (รับ cv2 image)"""
    if image is None: return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] < 32 or gray.shape[1] < 32: return 0.0
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_face_embedding(image_pil, mtcnn, resnet, device):
    """หาใบหน้า, crop, และสกัด embedding จาก PIL Image"""
    try:
        face_tensor = mtcnn(image_pil)
        if face_tensor is None:
            return None, None
        
        with torch.no_grad():
            embedding = resnet(face_tensor.unsqueeze(0).to(device))
        
        # แปลง tensor กลับเป็น cv2 image สำหรับการคำนวณความคมชัด
        face_cv2 = (face_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        face_cv2 = cv2.cvtColor(face_cv2, cv2.COLOR_RGB2BGR)

        return embedding.cpu().numpy().flatten(), face_cv2
    except Exception:
        return None, None

# --- Main Script ---
print("🚀 Starting Professional Dataset Filtering Process...")

# --- Initialization ---
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

resnet = InceptionResnetV1(pretrained='vggface2', device=device).eval()
mtcnn = MTCNN(image_size=IMAGE_SIZE, margin=0, min_face_size=20, device=device)

# --- User Input ---
if not os.path.exists(RAW_FOLDER) or not os.listdir(RAW_FOLDER):
    print(f"❌ Error: Raw data folder '{RAW_FOLDER}' not found or is empty.")
    exit()

person_name = input(f"1. Enter the person's name to filter (available: {', '.join(os.listdir(RAW_FOLDER))}): ")
person_raw_path = os.path.join(RAW_FOLDER, person_name)
if not os.path.exists(person_raw_path):
    print(f"❌ Error: Folder for '{person_name}' not found in '{RAW_FOLDER}'.")
    exit()

while True:
    try:
        num_final_images = int(input("2. How many final images do you want to keep?: "))
        if num_final_images > 0:
            break
        else:
            print("Please enter a positive number.")
    except ValueError:
        print("Please enter numbers only!")

# --- Step 1: Interactive Reference Image Capture ---
print("\n--- Step 1: Capture High-Quality Reference Images ---")
print(f"A camera window will open. Please capture {NUM_REFERENCE_IMAGES} high-quality photos.")
print("💡 Tips: Capture front, left, right, up, down, and smiling.")
print("Press 'c' to CAPTURE, 'q' to QUIT.")
time.sleep(2)

cap = cv2.VideoCapture(0)
reference_embeddings = []
captured_count = 0

while captured_count < NUM_REFERENCE_IMAGES:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()
    
    # วาดข้อความแนะนำ
    cv2.putText(display_frame, "Press 'c' to Capture", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(display_frame, f"Captured: {captured_count}/{NUM_REFERENCE_IMAGES}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    boxes, _ = mtcnn.detect(frame_pil)
    if boxes is not None:
        x1, y1, x2, y2 = [int(b) for b in boxes[0]]
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Reference Capture", display_frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('c'):
        # เมื่อกด capture, ประมวลผลภาพนั้น
        embedding, _ = get_face_embedding(frame_pil, mtcnn, resnet, device)
        if embedding is not None:
            reference_embeddings.append(embedding)
            captured_count += 1
            print(f"📸 Captured reference image {captured_count}/{NUM_REFERENCE_IMAGES}")
        else:
            print("⚠️ Could not detect a face clearly. Please try again.")

cap.release()
cv2.destroyAllWindows()

if len(reference_embeddings) < 1:
    print("❌ No reference images were captured. Exiting.")
    exit()

print(f"✅ Successfully captured {len(reference_embeddings)} reference embeddings.")
reference_embeddings = np.array(reference_embeddings)


# --- Step 2: Initial Quality Gate Filtering ---
print("\n--- Step 2: Filtering Raw Images with Quality Gates ---")
all_raw_images = [os.path.join(person_raw_path, f) for f in os.listdir(person_raw_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
high_quality_candidates = []

for img_path in tqdm(all_raw_images, desc="Analyzing Raw Images"):
    try:
        img_pil = Image.open(img_path).convert('RGB')
        
        # ด่านที่ 2 และ 3: ตรวจจับใบหน้าและเทียบกับภาพอ้างอิง
        embedding, face_cv2 = get_face_embedding(img_pil, mtcnn, resnet, device)
        
        if embedding is None:
            continue # ไม่ผ่านด่านตรวจจับใบหน้า

        # คำนวณความคล้ายกับภาพอ้างอิงทั้งหมด
        similarities = cosine_similarity(embedding.reshape(1, -1), reference_embeddings)
        max_similarity = np.max(similarities)

        if max_similarity < IDENTITY_SIMILARITY_THRESHOLD:
            continue # ไม่ผ่านด่านตรวจสอบตัวตน
        
        # ด่านที่ 1: ความคมชัด (ตรวจสอบกับใบหน้าที่ crop แล้ว)
        sharpness = calculate_sharpness(face_cv2)
        if sharpness < SHARPNESS_THRESHOLD:
            continue # ไม่ผ่านด่านความคมชัด

        # ถ้าผ่านทุกด่าน
        high_quality_candidates.append({
            'path': img_path,
            'embedding': embedding
        })

    except Exception as e:
        # print(f"Could not process {img_path}: {e}")
        continue

print(f"Found {len(high_quality_candidates)} high-quality candidate images.")

if len(high_quality_candidates) == 0:
    print("❌ No images passed the quality gates. Please try capturing again or adjust thresholds.")
    exit()
    
if num_final_images > len(high_quality_candidates):
    print(f"⚠️ Warning: You asked for {num_final_images} images, but only {len(high_quality_candidates)} candidates are available. Using all candidates.")
    num_final_images = len(high_quality_candidates)

# --- Step 3: Select for Diversity ---
print(f"\n--- Step 3: Selecting the {num_final_images} Most Diverse Images ---")

selected_images = []
# เริ่มต้นด้วยภาพแรกในลิสต์
first_image_data = high_quality_candidates.pop(0)
selected_images.append(first_image_data)

remaining_data = high_quality_candidates
remaining_embeddings = np.array([data['embedding'] for data in remaining_data])

pbar = tqdm(total=num_final_images, desc="Selecting for Diversity")
pbar.update(1)

while len(selected_images) < num_final_images and len(remaining_data) > 0:
    selected_embeddings = np.array([data['embedding'] for data in selected_images])
    
    similarity_matrix = cosine_similarity(remaining_embeddings, selected_embeddings)
    min_of_max_similarities = np.max(similarity_matrix, axis=1)
    most_diverse_idx = np.argmin(min_of_max_similarities)
    
    selected_images.append(remaining_data[most_diverse_idx])
    pbar.update(1)
    
    remaining_embeddings = np.delete(remaining_embeddings, most_diverse_idx, axis=0)
    del remaining_data[most_diverse_idx]

pbar.close()

# --- Step 4: Save the Final Dataset ---
print("\n--- Step 4: Saving the Final Filtered Dataset ---")
person_filtered_path = os.path.join(FILTERED_FOLDER, person_name)

if os.path.exists(person_filtered_path):
    shutil.rmtree(person_filtered_path)
os.makedirs(person_filtered_path)

for i, data in enumerate(selected_images):
    source_path = data['path']
    destination_path = os.path.join(person_filtered_path, f"{person_name}_{i+1}.jpg")
    shutil.copyfile(source_path, destination_path)

print(f"\n✅ Done! Saved {len(selected_images)} high-quality, diverse images to '{person_filtered_path}'")