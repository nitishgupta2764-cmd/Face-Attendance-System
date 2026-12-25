import csv
from datetime import datetime
import json
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE if (BASE / "dataset").exists() else BASE.parent

DATASET_DIR = ROOT / "dataset"
TRAINER_DIR = ROOT / "trainer"
ATTENDANCE_DIR = ROOT / "attendance"
STUDENTS_FILE = ROOT / "students.json"
MODEL_FILE = TRAINER_DIR / "trainer.yml"
LABELS_FILE = TRAINER_DIR / "labels.json"

TRAINER_DIR.mkdir(parents=True, exist_ok=True)
ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def get_students():
  if STUDENTS_FILE.exists():
    return json.loads(STUDENTS_FILE.read_text(encoding="utf-8"))
  return {"Student_001": "NITISH GUPTA"}


def train_model():
  students = get_students()
  folders = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

  faces, ids, label_map = [], [], {}
  for num, folder in enumerate(folders, start=1):
    imgs = [
        p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not imgs:
      continue
    sid = folder.name
    label_map[str(num)] = {"id": sid, "name": students.get(sid, sid)}
    for img_path in imgs:
      img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
      if img is not None:
        faces.append(np.asarray(img, dtype=np.uint8))
        ids.append(num)

  if not faces:
    print("Error: Train karne ke liye photos nahi mili.")
    return None, None

  model = cv2.face.LBPHFaceRecognizer_create()
  model.train(faces, np.array(ids, dtype=np.int32))
  model.write(str(MODEL_FILE))
  LABELS_FILE.write_text(json.dumps(label_map, indent=2), encoding="utf-8")
  print(f"Model trained on {len(faces)} photos ({len(label_map)} student(s)).")
  return model, label_map


def mark_present(sid, name, today, marked):
  if sid in marked:
    return
  now_time = datetime.now().strftime("%H:%M:%S")
  csv_file = ATTENDANCE_DIR / f"attendance_{today}.csv"
  new_file = not csv_file.exists()

  with open(csv_file, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if new_file:
      writer.writerow(["Student_ID", "Name", "Date", "Time", "Status"])
    writer.writerow([sid, name, today, now_time, "Present"])

  marked.add(sid)
  print(f"Marked Present: {name} ({sid}) at {now_time}")


def main():
  model, label_map = train_model()
  if not model or not label_map:
    return

  cam = cv2.VideoCapture(0)
  if not cam.isOpened():
    print("Error: Webcam open nahi ho pa raha hai.")
    return

  today = datetime.now().strftime("%Y-%m-%d")
  csv_file = ATTENDANCE_DIR / f"attendance_{today}.csv"
  marked = set()
  if csv_file.exists():
    with open(csv_file, "r", encoding="utf-8") as f:
      for row in csv.DictReader(f):
        if row.get("Student_ID"):
          marked.add(row["Student_ID"])

  print("Camera start ho gaya hai. Band karne ke liye 'q' dabayein.")

  while True:
    ok, frame = cam.read()
    if not ok:
      break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

    for (x, y, w, h) in faces:
      face_img = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
      pred_num, conf = model.predict(face_img)
      person = label_map.get(str(pred_num))

      if person and conf < 90:
        sid, name = person["id"], person["name"]
        text = f"{name} ({conf:.1f})"
        color = (0, 255, 0)
        mark_present(sid, name, today, marked)
      else:
        text = f"Unknown ({conf:.1f})"
        color = (0, 0, 255)

      cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
      cv2.putText(
          frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2
      )

    cv2.imshow("Face Attendance", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cam.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
