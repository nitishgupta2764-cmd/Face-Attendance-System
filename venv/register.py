from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def capture_faces(student_id: str, student_name: str, target_count: int = 30) -> None:
  student_dir = DATASET_DIR / student_id
  student_dir.mkdir(parents=True, exist_ok=True)

  cap = cv2.VideoCapture(0)
  if not cap.isOpened():
    print("Error: Webcam open nahi ho pa raha hai.")
    return

  count = 0
  print(
      f"{student_name} ({student_id}) ke liye {target_count} photos capture"
      " hongi. Rokne ke liye 'q' dabayein."
  )

  while count < target_count:
    ret, frame = cap.read()
    if not ret:
      break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
    )

    for x, y, w, h in faces:
      count += 1
      face_roi = gray[y : y + h, x : x + w]
      resized = cv2.resize(face_roi, (200, 200))
      cv2.imwrite(str(student_dir / f"{count}.jpg"), resized)

      cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
      cv2.putText(
          frame,
          f"Samples: {count}/{target_count}",
          (x, y - 10),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (0, 255, 0),
          2,
      )
      if count >= target_count:
        break

    cv2.imshow("Register Face", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cap.release()
  cv2.destroyAllWindows()
  print(f"Done! {count} images '{student_dir}' mein save ho gayi hain.")


if __name__ == "__main__":
  sid = input("Enter Student ID (e.g., Student_001): ").strip()
  sname = input("Enter Student Name: ").strip()
  if sid and sname:
    capture_faces(sid, sname)
import json
from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
VENV_DATASET_DIR = BASE_DIR / "venv" / "dataset"
ROOT_DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR = VENV_DATASET_DIR if VENV_DATASET_DIR.exists() else ROOT_DATASET_DIR

TRAINER_DIR = BASE_DIR / "trainer"
TRAINER_DIR.mkdir(parents=True, exist_ok=True)


def train_model() -> None:
  if not DATASET_DIR.exists():
    print("Error: 'dataset' folder nahi mila. Pehle register.py chalayein.")
    return

  student_folders = sorted(
      [p for p in DATASET_DIR.iterdir() if p.is_dir()],
      key=lambda p: p.name,
  )

  if not student_folders:
    print("Error: 'dataset' folder ke andar koi student folder nahi mila.")
    return

  faces = []
  labels = []
  label_map = {}

  for label_id, folder in enumerate(student_folders, start=1):
    image_files = [
        p
        for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not image_files:
      continue

    label_map[str(label_id)] = {
        "student_id": folder.name,
        "name": folder.name,
    }

    for img_path in image_files:
      img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
      if img is None:
        continue
      faces.append(np.asarray(img, dtype=np.uint8))
      labels.append(label_id)

  if not faces:
    print("Error: Training ke liye koi valid image nahi mili.")
    return

  recognizer = cv2.face.LBPHFaceRecognizer_create()
  recognizer.train(faces, np.array(labels, dtype=np.int32))

  model_path = TRAINER_DIR / "trainer.yml"
  labels_path = TRAINER_DIR / "labels.json"

  recognizer.write(str(model_path))
  with open(labels_path, "w", encoding="utf-8") as f:
    json.dump(label_map, f, indent=2)

  print(
      f"Training complete! {len(faces)} images se {len(label_map)} ID(s) train"
      " hue."
  )
  print(f"Model saved at: {model_path}")
  print(f"Labels saved at: {labels_path}")


if __name__ == "__main__":
  train_model()
