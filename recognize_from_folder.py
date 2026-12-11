import os
import pickle
import cv2
from deepface import DeepFace

DATASET_DIR = "dataset"
CACHE_FILE = "embeddings_cache.pkl"

# โมเดลที่เบาและไวบน CPU มากกว่า Facenet512 (ลองเปลี่ยนเป็น "SFace" หรือ "Facenet" ได้)
MODEL_NAME = "SFace"
THRESHOLD = 0.55              # ปรับให้เหมาะกับโมเดล (SFace cosine แนะนำราว 0.50 - 0.65; Facenet ราว 0.35 - 0.45)
RECOGNIZE_EVERY_N_FRAMES = 15 # เทียบหน้าทุกๆ 15 เฟรม เพื่อให้กล้องลื่นขึ้น
SMOOTH_ALPHA = 0.35           # ความนุ่มของกรอบ (0.1 = นิ่งมาก, 0.7 = ตามไว)
PREFERRED_CAMERA_INDEX = 0

FRAME_WIDTH = 480
FRAME_HEIGHT = 360


def open_camera(index):
    """เปิดกล้องด้วย CAP_DSHOW บน Windows หากอ่านภาพไม่ได้ให้ลองเปิดแบบปกติ"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap
        cap.release()
    return None


def find_working_camera(start_index=0):
    """ไล่หากล้องที่เปิดและอ่านภาพได้จริง (0, 1, 2)"""
    candidates = [start_index] + [i for i in range(3) if i != start_index]
    for idx in candidates:
        print(f"กำลังทดสอบกล้อง index {idx}...")
        cap = open_camera(idx)
        if cap is not None:
            print(f"เปิดกล้อง index {idx} สำเร็จ!")
            return cap, idx
    return None, None


def cosine_distance(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


def scan_dataset_files(root_dir):
    """รายการไฟล์รูปทั้งหมดในโฟลเดอร์ย่อยพร้อมเวลาแก้ไขล่าสุด"""
    file_entries = []
    if not os.path.exists(root_dir):
        return file_entries

    for person_folder in sorted(os.listdir(root_dir)):
        person_path = os.path.join(root_dir, person_folder)
        if not os.path.isdir(person_path):
            continue

        for img_file in sorted(os.listdir(person_path)):
            if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                full_path = os.path.join(person_path, img_file)
                mtime = os.path.getmtime(full_path)
                file_entries.append((person_folder, img_file, full_path, mtime))
    return file_entries


def load_database_embeddings(root_dir, force_rebuild=False):
    """โหลด embedding จากแคชถ้าไฟล์ในโฟลเดอร์ไม่เปลี่ยน หากเปลี่ยนหรือกด [R] จะคำนวณใหม่"""
    current_entries = scan_dataset_files(root_dir)
    signature = [(p, f, m) for p, f, _, m in current_entries]

    if not force_rebuild and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as fp:
                cached = pickle.load(fp)
            if cached.get("model_name") == MODEL_NAME and cached.get("signature") == signature:
                print(f"โหลดฐานข้อมูลจากแคชสำเร็จ ({len(cached['records'])} รูป)")
                return cached["records"]
        except Exception:
            pass

    print(f"กำลังสร้าง embedding ด้วยโมเดล {MODEL_NAME} ({len(current_entries)} รูป)...")
    db_records = []
    for person_folder, img_file, img_path, _ in current_entries:
        try:
            objs = DeepFace.represent(
                img_path=img_path,
                model_name=MODEL_NAME,
                detector_backend="skip",
                enforce_detection=False
            )
            if objs and "embedding" in objs[0]:
                db_records.append({
                    "name": person_folder,
                    "file": img_file,
                    "embedding": objs[0]["embedding"]
                })
        except Exception as e:
            print(f"ข้ามไฟล์ {img_path} เนื่องจาก: {e}")

    try:
        with open(CACHE_FILE, "wb") as fp:
            pickle.dump(
                {
                    "model_name": MODEL_NAME,
                    "signature": signature,
                    "records": db_records,
                },
                fp
            )
    except Exception as e:
        print(f"บันทึกแคชไม่สำเร็จ: {e}")

    return db_records


def main():
    db = load_database_embeddings(DATASET_DIR, force_rebuild=False)
    print(f"พร้อมใช้งาน: ฐานข้อมูลทั้งหมด {len(db)} รูป")

    if len(db) == 0:
        raise RuntimeError(
            f"ไม่พบรูปในโฟลเดอร์ '{DATASET_DIR}' กรุณารัน collect_faces.py เพื่อเก็บภาพก่อนครับ"
        )

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("ไม่พบไฟล์โมเดล Haar Cascade ใน OpenCV")

    cap, cam_index = find_working_camera(PREFERRED_CAMERA_INDEX)
    if cap is None:
        raise RuntimeError(
            "ไม่พบกล้องเว็บแคมที่ใช้งานได้ (index 0, 1, 2)\n"
            "ลองเช็ก: 1) ปิด Zoom/Teams/OBS ที่ใช้กล้องอยู่  2) เปิดสิทธิ์กล้องใน Windows Settings"
        )

    frame_count = 0
    smooth_box = None
    missed_frames = 0
    last_label = "Scanning..."
    last_color = (0, 255, 255)

    print("ปุ่มใช้งาน: [R] = โหลดรูปใหม่ | [V] = สลับกล้อง | [Q] = ออก")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"อ่านภาพจากกล้อง index {cam_index} ไม่ได้ กำลังลองสลับกล้อง...")
            cap.release()
            cap, cam_index = find_working_camera((cam_index + 1) % 3)
            if cap is None:
                print("ไม่สามารถเชื่อมต่อกล้องได้ กรุณาเช็กการเชื่อมต่อแล้วรันใหม่")
                break
            continue

        frame_count += 1
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=6,
            minSize=(75, 75)
        )

        if len(faces) > 0:
            missed_frames = 0
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            target_box = [float(x), float(y), float(w), float(h)]

            if smooth_box is None:
                smooth_box = target_box
            else:
                smooth_box = [
                    (1.0 - SMOOTH_ALPHA) * old + SMOOTH_ALPHA * new
                    for old, new in zip(smooth_box, target_box)
                ]

            if frame_count % RECOGNIZE_EVERY_N_FRAMES == 0:
                pad = int(0.18 * w)
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(frame.shape[1], x + w + pad)
                y2 = min(frame.shape[0], y + h + pad)
                face_crop = frame[y1:y2, x1:x2]

                # ย่อภาพใบหน้าก่อนส่งเข้าโมเดลเพื่อลดเวลาคำนวณบน CPU
                face_small = cv2.resize(face_crop, (112, 112))

                try:
                    live_objs = DeepFace.represent(
                        img_path=face_small,
                        model_name=MODEL_NAME,
                        detector_backend="skip",
                        enforce_detection=False
                    )
                    live_vec = live_objs[0]["embedding"]

                    best_record = min(
                        db,
                        key=lambda rec: cosine_distance(live_vec, rec["embedding"])
                    )
                    best_dist = cosine_distance(live_vec, best_record["embedding"])
                    similarity_pct = max(
                        0.0, min(100.0, (1.0 - (best_dist / THRESHOLD)) * 100.0)
                    )

                    if best_dist <= THRESHOLD:
                        last_label = (
                            f"{best_record['name']} ({similarity_pct:.1f}% | d={best_dist:.2f})"
                        )
                        last_color = (0, 220, 0)
                    else:
                        last_label = (
                            f"Unknown ({similarity_pct:.1f}% | d={best_dist:.2f})"
                        )
                        last_color = (0, 0, 255)
                except Exception:
                    last_label = "Analyzing..."
                    last_color = (0, 255, 255)
        else:
            missed_frames += 1
            if missed_frames > 3:
                smooth_box = None
                last_label = "Scanning..."
                last_color = (0, 255, 255)

        if smooth_box is not None:
            sx, sy, sw, sh = [int(round(v)) for v in smooth_box]
            cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), last_color, 2)
            cv2.putText(
                frame,
                last_label,
                (sx, max(sy - 10, 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                last_color,
                2
            )

        cv2.putText(
            frame,
            f"{MODEL_NAME} | DB: {len(db)} | [R] Reload [V] Cam [Q] Quit",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2
        )

        cv2.imshow("Code 2: Face Recognition (Smooth)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            db = load_database_embeddings(DATASET_DIR, force_rebuild=True)
        elif key == ord("v"):
            cap.release()
            new_cap, new_idx = find_working_camera((cam_index + 1) % 3)
            if new_cap is not None:
                cap, cam_index = new_cap, new_idx
            else:
                print("ไม่พบกล้องตัวอื่น กำลังเปิดกล้องเดิมต่อ...")
                cap = open_camera(cam_index)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()