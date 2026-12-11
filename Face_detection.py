import cv2

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("ไม่พบกล้องเว็บแคม ลองเปลี่ยนเลข 0 เป็น 1")

# ตั้งค่าเริ่มต้นของกล้องและตัวกรอง
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

min_neighbors = 6      # ยิ่งสูงยิ่งกรองกรอบหลอกได้ดี (แนะนำ 5-8)
smooth_alpha = 0.35    # ความไวต่อการเปลี่ยนพิกัด (0.1 = นิ่งมากแต่ตามช้า, 0.7 = ตามไวแต่สั่นง่าย)
hold_max_frames = 3    # ยอมให้หายไปได้สูงสุดกี่เฟรมก่อนจะลบทิ้ง

smooth_box = None      # เก็บพิกัด [x, y, w, h] แบบทศนิยมที่ปรับให้เรียบแล้ว
missed_frames = 0      # นับจำนวนเฟรมที่หาหน้าไม่เจอติดต่อกัน

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # พลิกภาพแนวนอนเหมือนกระจก ให้เด็กขยับตามง่ายขึ้น
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ปรับสมดุลแสงเล็กน้อยให้เห็นรายละเอียดใบหน้าชัดขึ้นในห้องที่แสงไม่สม่ำเสมอ
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=min_neighbors,
        minSize=(80, 80)
    )

    if len(faces) > 0:
        missed_frames = 0
        # เลือกใบหน้าที่ใหญ่ที่สุดเป็นหลักเพื่อทดสอบความนิ่งของกรอบ
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        target_box = [float(x), float(y), float(w), float(h)]

        if smooth_box is None:
            smooth_box = target_box
        else:
            # ผสมพิกัดเก่ากับใหม่ (Exponential Moving Average) ลดอาการกรอบสั่น
            smooth_box = [
                (1.0 - smooth_alpha) * old + smooth_alpha * new
                for old, new in zip(smooth_box, target_box)
            ]
    else:
        missed_frames += 1
        if missed_frames > hold_max_frames:
            smooth_box = None

    if smooth_box is not None:
        sx, sy, sw, sh = [int(round(v)) for v in smooth_box]
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Face ({sw}x{sh})",
            (sx, max(sy - 10, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        f"minNeighbors: {min_neighbors} ([/]) | alpha: {smooth_alpha:.2f} (-/=) | Q: quit",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        2
    )

    cv2.imshow("Stable Face Detection Lab", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("]"):
        min_neighbors = min(15, min_neighbors + 1)
    elif key == ord("["):
        min_neighbors = max(1, min_neighbors - 1)
    elif key == ord("="):
        smooth_alpha = min(1.0, round(smooth_alpha + 0.05, 2))
    elif key == ord("-"):
        smooth_alpha = max(0.05, round(smooth_alpha - 0.05, 2))

cap.release()
cv2.destroyAllWindows()