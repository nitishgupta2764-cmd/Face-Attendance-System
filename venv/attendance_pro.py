import csv
from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE if (BASE / "dataset").exists() else BASE.parent

DATASET_DIR = ROOT / "dataset"
TRAINER_DIR = ROOT / "trainer"
ATTENDANCE_DIR = ROOT / "attendance"
UNKNOWN_DIR = ROOT / "unknown_faces"
STUDENTS_FILE = ROOT / "students.json"
MODEL_FILE = TRAINER_DIR / "trainer.yml"
LABELS_FILE = TRAINER_DIR / "labels.json"

for d in (DATASET_DIR, TRAINER_DIR, ATTENDANCE_DIR, UNKNOWN_DIR):
  d.mkdir(parents=True, exist_ok=True)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

CONFIRM_FRAMES = 5
CONFIDENCE_MAX = 88.0
LATE_TIME = "09:15:00"

app = None  # Ek hi global main window


def bring_to_front():
  if app and app.winfo_exists():
    app.deiconify()
    app.lift()
    app.attributes("-topmost", True)
    app.after(200, lambda: app.attributes("-topmost", False))
    app.focus_force()


def get_students():
  if not STUDENTS_FILE.exists():
    STUDENTS_FILE.write_text("{}", encoding="utf-8")
  return json.loads(STUDENTS_FILE.read_text(encoding="utf-8"))


def save_students(data):
  STUDENTS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def register_student():
  sid = simpledialog.askstring("Register", "Student ID (e.g. Student_002):", parent=app)
  if not sid or not sid.strip():
    bring_to_front()
    return
  name = simpledialog.askstring("Register", "Student Name:", parent=app)
  if not name or not name.strip():
    bring_to_front()
    return

  sid, name = sid.strip(), name.strip()
  students = get_students()
  students[sid] = name
  save_students(students)

  folder = DATASET_DIR / sid
  folder.mkdir(parents=True, exist_ok=True)

  cam = cv2.VideoCapture(0)
  count = 0

  while count < 30:
    ok, frame = cam.read()
    if not ok:
      break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

    for (x, y, w, h) in faces:
      count += 1
      face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
      cv2.imwrite(str(folder / f"{count}.jpg"), face_img)
      cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
      cv2.putText(frame, f"{name}: {count}/30", (x, y-10),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
      if count >= 30:
        break

    cv2.imshow("Register Face ('q' to stop)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cam.release()
  cv2.destroyAllWindows()
  bring_to_front()
  messagebox.showinfo("Done", f"{name} ({sid}) ke {count} photos save ho gaye.", parent=app)
  bring_to_front()


def train_model(show_msg=True):
  students = get_students()
  folders = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

  faces, ids, label_map = [], [], {}
  for num, folder in enumerate(folders, start=1):
    imgs = list(folder.glob("*.jpg"))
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
    if show_msg:
      bring_to_front()
      messagebox.showwarning("Warning", "Train karne ke liye photos nahi mili.", parent=app)
      bring_to_front()
    return None, None

  model = cv2.face.LBPHFaceRecognizer_create()
  model.train(faces, np.array(ids, dtype=np.int32))
  model.write(str(MODEL_FILE))
  LABELS_FILE.write_text(json.dumps(label_map, indent=2), encoding="utf-8")

  if show_msg:
    bring_to_front()
    messagebox.showinfo("Trained", f"{len(faces)} photos par model train ho gaya.", parent=app)
    bring_to_front()
  return model, label_map


def take_attendance():
  model, label_map = train_model(show_msg=False)
  if not model or not label_map:
    bring_to_front()
    messagebox.showwarning("Warning", "Pehle kam se kam 1 student register karein.", parent=app)
    bring_to_front()
    return

  cam = cv2.VideoCapture(0)
  today = datetime.now().strftime("%Y-%m-%d")
  csv_file = ATTENDANCE_DIR / f"attendance_{today}.csv"

  already_marked = set()
  if csv_file.exists():
    with open(csv_file, "r", encoding="utf-8") as f:
      for row in csv.DictReader(f):
        already_marked.add(row.get("Student_ID"))

  streak = {}
  last_unknown = 0.0

  while True:
    ok, frame = cam.read()
    if not ok:
      break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    seen = set()

    for (x, y, w, h) in faces:
      face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
      pred_num, conf = model.predict(face_img)
      person = label_map.get(str(pred_num))

      if person and conf < CONFIDENCE_MAX:
        sid, name = person["id"], person["name"]
        seen.add(sid)
        streak[sid] = streak.get(sid, 0) + 1

        if streak[sid] >= CONFIRM_FRAMES and sid not in already_marked:
          now_time = datetime.now().strftime("%H:%M:%S")
          status = "Late" if now_time > LATE_TIME else "Present"
          new_file = not csv_file.exists()
          with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
              writer.writerow(["Student_ID", "Name", "Date", "Time", "Status"])
            writer.writerow([sid, name, today, now_time, status])
          already_marked.add(sid)

        tag = "MARKED" if sid in already_marked else f"{streak[sid]}/{CONFIRM_FRAMES}"
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} [{tag}]", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
      else:
        if datetime.now().timestamp() - last_unknown > 5.0:
          fname = datetime.now().strftime("unknown_%Y%m%d_%H%M%S.jpg")
          cv2.imwrite(str(UNKNOWN_DIR / fname), frame[y:y+h, x:x+w])
          last_unknown = datetime.now().timestamp()

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(frame, "Unknown", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    for sid in list(streak):
      if sid not in seen:
        streak[sid] = 0

    cv2.imshow("Attendance ('q' to stop)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cam.release()
  cv2.destroyAllWindows()
  bring_to_front()


def show_report():
  students = get_students()
  files = sorted(ATTENDANCE_DIR.glob("attendance_*.csv"))
  sessions = len(files)

  today = datetime.now().strftime("%Y-%m-%d")
  today_file = ATTENDANCE_DIR / f"attendance_{today}.csv"
  today_status = {}
  if today_file.exists():
    with open(today_file, "r", encoding="utf-8") as f:
      for row in csv.DictReader(f):
        today_status[row["Student_ID"]] = row.get("Status", "Present")

  total_days = {sid: 0 for sid in students}
  for fp in files:
    with open(fp, "r", encoding="utf-8") as f:
      for row in csv.DictReader(f):
        sid = row.get("Student_ID")
        if sid in total_days:
          total_days[sid] += 1

  absent = []
  report_lines = [f"Date: {today} | Sessions: {sessions}", "-" * 40]
  for sid, name in students.items():
    st = today_status.get(sid, "Absent")
    if st == "Absent":
      absent.append(f"{name} ({sid})")
    pct = (total_days[sid] / sessions * 100) if sessions else 0.0
    report_lines.append(f"{name} ({sid}) -> {st} | Overall: {pct:.1f}%")

  report_lines.append("-" * 40)
  report_lines.append("Absent Today: " + (", ".join(absent) if absent else "None"))

  bring_to_front()
  messagebox.showinfo("Report", "\n".join(report_lines), parent=app)
  bring_to_front()


def main():
  global app
  get_students()
  app = tk.Tk()
  app.title("Face Attendance")
  app.geometry("320x300")

  tk.Label(app, text="Face Attendance System", font=("Segoe UI", 13, "bold")).pack(pady=12)
  tk.Button(app, text="1. Register Student", width=24, height=2, command=register_student).pack(pady=4)
  tk.Button(app, text="2. Train Model", width=24, height=2, command=lambda: train_model(True)).pack(pady=4)
  tk.Button(app, text="3. Start Attendance", width=24, height=2, command=take_attendance).pack(pady=4)
  tk.Button(app, text="4. View Report", width=24, height=2, command=show_report).pack(pady=4)

  app.mainloop()


if __name__ == "__main__":
  main()
