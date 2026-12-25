# Face Attendance System

A Python-based face recognition attendance system using OpenCV (LBPH), Haar Cascades, and a Tkinter GUI, designed for student registration, model training, live attendance logging, and CSV report viewing.

# Features
- Student Registration: Capture face samples and map student IDs to names via `students.json`.
- Model Training: Train an LBPH face recognizer for local identification.
- Live Attendance (GUI & CLI):** Mark attendance in real time and save unknown face snapshots.
- Reports: View daily attendance summaries and overall percentages.
- Privacy-Friendly Git Setup: Ignores virtual environments, raw face datasets, trained weights, and attendance CSVs via `.gitignore`.

# Project Structure
- `venv/attendance_pro.py` — All-in-one Tkinter GUI application
- `venv/attendance.py` — Lightweight CLI version
- `venv/students.json` — Student ID-to-name mapping
- `.gitignore` — Excludes sensitive/runtime data (`venv/`, `dataset/`, `trainer/*.yml`, `attendance/*.csv`, `unknown_faces/`)

# How to Run
1. Create and activate a Python virtual environment, then install OpenCV (with `contrib` modules for LBPH) and NumPy.
2. Run the GUI app:
   ```bash
   python venv/attendance_pro.py
