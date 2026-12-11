import os
import cv2

SAVE_ROOT = "dataset"
TARGET_COUNT = 20          # จำนวนรูปที่ต้องการเก็บต่อคน
DEFAULT_CAMERA_INDEX = 0   # เปลี่ยนเป็น 1 หรือ 2 หากกล้องตัวหลักอยู่เลขอื่น


def open_camera(index):
    """เปิดกล้องด้วย CAP_DSHOW บน Windows หากไม่ได้ให้ลองเปิดแบบปกติ"""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def main():
    person_name = input("พิมพ์ชื่อ (ภาษาอังกฤษ เช่น ton, ploy): ").strip().lower()
    if not person_name:
        person_name = "person_1"

    person_dir = os.path.join(SAVE_ROOT, person_name)
    os.makedirs(person_dir, exist_ok=True)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("ไม่พบไฟล์โมเดล Haar Cascade ใน OpenCV")

    cam_index = DEFAULT_CAMERA_INDEX
    cap = open_camera(cam_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"ไม่พบกล้องเว็บแคมที่ index {cam_index} "
            "(ลองปิดแอปที่ใช้กล้องอยู่, เช็กสิทธิ์กล้องใน Windows หรือเปลี่ยน DEFAULT_CAMERA_INDEX)"
        )

    existing_files = [
        f for f in os.listdir(person_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    saved_count = len(existing_files)
    just_added = 0

    print(f"พร้อมเก็บภาพของ '{person_name}' ที่โฟลเดอร์: {person_dir}")
    print("ปุ่มใช้งาน: [C] = ถ่ายรูปเก็บ | [V] = สลับกล้อง 0/1/2 | [Q] = ออกจากโปรแกรม")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"อ่านภาพจากกล้อง index {cam_index} ไม่ได้ ลองกด 'V' เพื่อสลับกล้อง หรือ 'Q' เพื่อออก")
            key = cv2.waitKey(100) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("v"):
                cap.release()
                cam_index = (cam_index + 1) % 3
                cap = open_camera(cam_index)
                print(f"สลับไปลองกล้อง index {cam_index}...")
            continue

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=6,
            minSize=(90, 90)
        )

        face_crop = None
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

            pad = int(0.18 * w)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)
            face_crop = frame[y1:y2, x1:x2]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "Ready - Press 'C' to capture",
                (x, max(y - 10, 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"Name: {person_name} | Cam: {cam_index} | Captured: {just_added}/{TARGET_COUNT} (Total: {saved_count})",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2
        )
        cv2.putText(
            frame,
            "[C] Capture   [V] Switch Cam   [Q] Quit",
            (12, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.imshow("Code 1: Capture 20 Face Images", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("v"):
            cap.release()
            cam_index = (cam_index + 1) % 3
            cap = open_camera(cam_index)
            print(f"สลับไปใช้กล้อง index {cam_index}")
        elif key == ord("c"):
            if face_crop is not None and face_crop.size > 0:
                resized_face = cv2.resize(face_crop, (224, 224))
                saved_count += 1
                just_added += 1
                file_path = os.path.join(
                    person_dir, f"{person_name}_{saved_count:03d}.jpg"
                )
                cv2.imwrite(file_path, resized_face)
                print(f"บันทึกรูปที่ {just_added}/{TARGET_COUNT} -> {file_path}")

                if just_added >= TARGET_COUNT:
                    print("ครบ 20 รูปตามที่กำหนดแล้ว!")
                    break
            else:
                print("ยังไม่พบใบหน้าในกรอบ ลองหันหน้าเข้ากล้องให้อยู่ในระยะเหมาะสมก่อนครับ")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
