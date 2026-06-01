"""
collect_data.py (ระบบบันทึกพิกัดมือ 2 ข้าง จำนวน 30 เฟรมต่อเนื่องลงไฟล์ .json)
======================================================================
"""

import cv2
import mp_hands as mp
import os
import json
import time
import sys
import numpy as np

# --- CONFIGURATION ---
SEQUENCE_LENGTH = 30  # ความยาวเฟรมต่อเนื่องต่อ 1 ท่าทาง
NUM_SAMPLES = 100     # จำนวนตัวอย่างที่ต้องเก็บต่อ 1 คำศัพท์

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7
)

# รายชื่อคำศัพท์สำหรับโมเดลจดจำ
word_list = [
    'ฉัน',
    'ขอโทษ',
    'idle'
]

def collect_data(label, num_samples=NUM_SAMPLES):
    save_path = f"data/{label}"
    os.makedirs(save_path, exist_ok=True) # สร้างโฟลเดอร์สำหรับเก็บคำศัพท์หากยังไม่มี
    
    existing_files = [f for f in os.listdir(save_path) if f.endswith('.json')]
    existing_count = len(existing_files)

    cap = cv2.VideoCapture(0)
    print(f"\n📸 เตรียมเก็บคำว่า: '{label}' (จำนวน {num_samples} ตัวอย่าง)")
    print("   -> กติกาใหม่: กด SPACEBAR เพื่อเริ่มเก็บทีละ 1 ตัวอย่าง (เก็บเสร็จระบบจะหยุดรอ ไม่รันยาวให้เหนื่อย)")
    print("   -> กด Q เพื่อออก")
    
    is_active = False
    sample_idx = 0
    sequence_buffer = []

    while sample_idx < num_samples:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        current_frame_landmarks = [0.0] * 126 # อาเรย์ว่างสำหรับเก็บพิกัดมือสองข้าง (63 * 2)
        hand_data = {}

        if result.multi_hand_landmarks and result.multi_handedness:
            # วาดจุดเชื่อมโยงและแยกแยะข้อมูลพิกัดมือซ้าย/มือขวา
            for i, hand_lm in enumerate(result.multi_hand_landmarks):
                mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
                side = result.multi_handedness[i].classification[0].label
                pts = [v for lm in hand_lm.landmark for v in (lm.x, lm.y, lm.z)]
                hand_data[side] = pts

            # รวมพิกัดมือขวาและซ้ายเข้าด้วยกัน (ถ้าไม่มีให้แทนค่าด้วย 0)
            right_hand = hand_data.get('Right', [0.0] * 63)
            left_hand = hand_data.get('Left', [0.0] * 63)
            current_frame_landmarks = right_hand + left_hand

        # ระบบนับถอยหลัง 3 วินาทีก่อนเริ่มบันทึกเฟรม
        if is_active and len(sequence_buffer) == 0:
            for countdown in range(3, 0, -1):
                ret, frame_count = cap.read()
                if ret:
                    frame_count = cv2.flip(frame_count, 1)
                    cv2.putText(frame_count, f"START IN: {countdown}", (w//2 - 150, h//2), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 4, cv2.LINE_AA)
                    cv2.imshow("Data Collection (Dynamic Sign Language)", frame_count)
                    cv2.waitKey(1000)

        # บันทึกพิกัดลงบัฟเฟอร์เมื่อเปิดใช้งานสถานะ Recording
        if is_active:
            sequence_buffer.append(current_frame_landmarks)
            
            # บันทึกข้อมูลลงไฟล์ .json เมื่อเก็บพิกัดครบ 30 เฟรมต่อเนื่อง
            if len(sequence_buffer) == SEQUENCE_LENGTH:
                actual_idx = existing_count + sample_idx
                file_file = f"{save_path}/{actual_idx}.json"
                with open(file_file, 'w') as f:
                    json.dump(sequence_buffer, f)
                
                sample_idx += 1
                sequence_buffer = [] 
                print(f"   >> บันทึกตัวอย่างที่ {sample_idx}/{num_samples} สำเร็จ")
                is_active = False # ปรับสถานะกลับไปหยุดพักรอรอบถัดไป

        # วาดแถบสถานะแสดงข้อมูลบนหน้าจอ OpenCV
        if is_active:
            status_text = f"RECORDING SAMPLE ({sample_idx + 1}/{num_samples})"
            status_color = (0, 255, 0)
        else:
            status_text = f"PAUSED: PRESS SPACE FOR SAMPLE {sample_idx + 1}"
            status_color = (0, 165, 255)

        cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Frame In Sequence: {len(sequence_buffer)}/{SEQUENCE_LENGTH}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow("Data Collection (Dynamic Sign Language)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord(' '): is_active = True

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    target_words = [sys.argv[1]] if len(sys.argv) > 1 else word_list
    for word in target_words:
        input(f"\n⏸️ ตั้งท่าเตรียมพร้อมสำหรับคำว่า '{word}' แล้วกด Enter...")
        collect_data(word)