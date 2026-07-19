from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import date, datetime
from deepface import DeepFace

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2, base64, numpy as np

# ================= FIREBASE =================
import firebase_admin
from firebase_admin import credentials, db

cred = credentials.Certificate("firebase.json")  
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://smart-attendance-system-31044-default-rtdb.firebaseio.com/'   # 🔁 change
})

# ================= APP =================
app = Flask(__name__)
app.secret_key = "attendance_secret_key"

FACE_DB = "faces"
os.makedirs(FACE_DB, exist_ok=True)

MODEL_NAME = "SFace"
DETECTOR = "opencv"


# ================= HOME =================
@app.route('/')
def home():
    return render_template('index.html')
# ================= ABOUT =================
@app.route('/about')
def about():
    return render_template('about.html')

# ================= CONTACT =================
@app.route('/contact', methods=['GET','POST'])
def contact():
    if request.method == 'POST':
        db.reference("contacts").push({
            "name": request.form['name'],
            "email": request.form['email'],
            "subject": request.form['subject'],
            "message": request.form['message']
        })
        flash("Message sent successfully ✅")
        return redirect(url_for('contact'))

    return render_template('contact.html')


# ================= REGISTER =================
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':

        username = request.form['username']
        user_ref = db.reference(f'users/{username}')

        if user_ref.get():
            flash("Username already exists ❌")
            return redirect(url_for('register'))

        user_ref.set({
            "fullname": request.form['fullname'],
            "email": request.form['email'],
            "phone": request.form['phone'],
            "password": generate_password_hash(request.form['password'])
        })

        flash("Registration Successful ✅")
        return redirect(url_for('login'))

    return render_template('register.html')


# ================= LOGIN =================
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':

        username = request.form['username']
        password = request.form['password']

        user = db.reference(f'users/{username}').get()

        if user and check_password_hash(user["password"], password):

            session['user'] = username

            if username == "admin":
                return redirect(url_for('admin'))

            flash("Login Successful ✅")
            return redirect(url_for('dashboard'))

        flash("Invalid Username or Password ❌")
        return redirect(url_for('login'))

    return render_template('login.html')


# ================= DASHBOARD =================
@app.route('/dashboard')
def dashboard():
    u = session.get('user')

    if not u:
        return redirect(url_for('login'))

    records = db.reference(f'attendance/{u}').get() or []
    user = db.reference(f'users/{u}').get()

    total = 30
    present = len(records)
    absent = total - present

    return render_template(
        "dashboard.html",
        user=user,
        present=present,
        absent=absent,
        total=total
    )


# ================= ADMIN =================
@app.route('/admin')
def admin():
    if session.get('user') != "admin":
        return redirect(url_for('login'))

    users = db.reference('users').get() or {}
    attendance = db.reference('attendance').get() or {}

    total_users = len(users)
    total_records = sum(len(v) for v in attendance.values())

    return render_template(
        "admin.html",
        users=users,
        attendance=attendance,
        total_users=total_users,
        total_records=total_records
    )

@app.route('/monthly_report/<username>')
def monthly_report(username):

    if session.get('user') != "admin":
        return redirect(url_for('login'))

    records = db.reference(f'attendance/{username}').get() or []

    report = {}

    for r in records:
        month = r["date"][:7]   # YYYY-MM

        if month not in report:
            report[month] = 0

        report[month] += 1

    return render_template(
        "monthly_report.html",
        report=report,
        username=username
    )
# ================= MARK PAGE =================
@app.route('/mark_attendance_page')
def mark_attendance_page():
    if 'user' not in session:
        return redirect(url_for('login'))

    return render_template('mark_attendance_page.html')


# ================= MARK ATTENDANCE =================
@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():

    u = session.get('user')

    if not u:
        return jsonify({"status":"fail","msg":"Login required"})

    try:
        data = request.get_json()

        if not data or 'image' not in data:
            return jsonify({"status":"fail","msg":"No image received"})

        now = datetime.now()
        today = str(date.today())

        # ===== Decode Image =====
        img = base64.b64decode(data['image'].split(',')[1])
        np_img = np.frombuffer(img, np.uint8)
        frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"status":"fail","msg":"Invalid image"})

        path = os.path.join(FACE_DB, f"{u}.npy")

        # ===== FACE DETECT =====
        faces = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=DETECTOR,
            enforce_detection=False
        )

        if len(faces) == 0:
            return jsonify({"status":"fail","msg":"No face detected ❌"})

        # ===== EMBEDDING =====
        live = DeepFace.represent(
            img_path=frame,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR,
            enforce_detection=False
        )[0]["embedding"]

        if not os.path.exists(path):
            np.save(path, live)
            return jsonify({"status":"success","msg":"Face Registered ✅"})

        stored = np.load(path)

        sim = np.dot(stored, live) / (
            np.linalg.norm(stored) * np.linalg.norm(live)
        )

        attendance_ref = db.reference(f'attendance/{u}')
        records = attendance_ref.get() or []

        if sim > 0.4:

            if not any(r["date"] == today for r in records):

                records.append({
                    "date": today,
                    "time": now.strftime("%H:%M:%S"),
                    "status": "Present"
                })

                attendance_ref.set(records)

                return jsonify({"status":"success","msg":"Attendance Marked ✅"})

            return jsonify({"status":"warning","msg":"Already marked ⚠️"})

        return jsonify({"status":"fail","msg":"Face not match ❌"})

    except Exception as e:
        return jsonify({"status":"error","msg":str(e)})


# ================= RECORDS =================
@app.route('/records')
def records():
    u = session.get('user')

    if not u:
        return redirect(url_for('login'))

    records = db.reference(f'attendance/{u}').get() or []

    return render_template(
        'records.html',
        records=records,
        username=u
    )


# ================= PROFILE =================
@app.route('/profile')
def profile():
    u = session.get('user')

    if not u:
        return redirect(url_for('login'))

    user = db.reference(f'users/{u}').get()
    records = db.reference(f'attendance/{u}').get() or []

    present = len(records)
    total = 30
    absent = total - present

    return render_template(
        'profile.html',
        user=user,
        records=records,
        username=u,
        present=present,
        absent=absent
    )


# ================= LOGOUT =================
@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully 👋")
    return redirect(url_for('home'))


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)