import cv2
import face_recognition
import numpy as np
import os
import pandas as pd
from datetime import datetime
import openpyxl
from openpyxl.drawing.image import Image as ExcelImage

# --- SETTINGS ---
path = 'KnownFaces'
proof_path = 'AttendanceProofs'
db_file = 'students.csv'

os.makedirs(path, exist_ok=True)
os.makedirs(proof_path, exist_ok=True)

# 1. LOAD DATABASE
try:
    student_db = pd.read_csv(db_file).set_index('ID').to_dict('index')
    print("Student Database loaded successfully!")
except FileNotFoundError:
    print(f"Error: {db_file} not found. Please create it first.")
    exit()

images = []
classNames = []
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    if curImg is not None:
        images.append(curImg)
        classNames.append(os.path.splitext(cl)[0].lower()) 

# 2. ENCODE FACES
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            encodeList.append(face_recognition.face_encodings(img)[0])
        except IndexError:
            pass
    return encodeList

print("Learning faces... Please wait.")
encodeListKnown = findEncodings(images)
print('System Ready! Starting Camera...')

# --- INSTANT LOCK (Prevents Double Scanning) ---
session_marked = []

# 3. EXCEL & PHOTO PROOF FUNCTION
def markAttendance(student_id, original_frame):
    today_date = datetime.now().strftime('%Y-%m-%d')
    excel_file = f'Attendance_{today_date}.xlsx'
    
    # Create the Excel file if it's a new day
    if not os.path.exists(excel_file):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Daily Attendance"
        ws.append(['ID', 'FullName', 'Year', 'Branch', 'Time', 'Proof Image'])
        ws.column_dimensions['F'].width = 15 
        wb.save(excel_file)

    wb = openpyxl.load_workbook(excel_file)
    ws = wb.active
    
    marked_ids = [str(cell.value) for cell in ws['A'][2:] if cell.value is not None]
    
    if student_id not in marked_ids:
        now = datetime.now()
        time_str = now.strftime('%H:%M:%S')
        details = student_db.get(student_id, {"FullName": "Unknown", "Year": "N/A", "Branch": "N/A"})
        
        # Save Photo
        proof_filename = f"{proof_path}/{student_id}_{now.strftime('%H-%M-%S')}.jpg"
        cv2.imwrite(proof_filename, original_frame)
        
        # Add Data to Excel
        next_row = ws.max_row + 1
        ws.append([student_id, details['FullName'], details['Year'], details['Branch'], time_str])
        ws.row_dimensions[next_row].height = 65
        
        # Embed Image
        img_for_excel = ExcelImage(proof_filename)
        img_for_excel.width = 80  
        img_for_excel.height = 80
        ws.add_image(img_for_excel, f'F{next_row}')
        
        wb.save(excel_file)
        print(f"\n✅ {details['FullName'].upper()} MARKED PRESENT at {time_str}!")

# 4. START SCANNER
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success: break

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4 

        if matches[matchIndex]:
            student_id = classNames[matchIndex]
            details = student_db.get(student_id, {"FullName": student_id.upper()})
            display_name = details['FullName'].upper()
            
            # --- THE FIX: Instant Lock to prevent double photos/entries ---
            if student_id not in session_marked:
                session_marked.append(student_id) # Lock it immediately!
                markAttendance(student_id, img)   # Process Excel in the background
            
            # --- UI: Always show PRESENT on camera ---
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2-55), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, display_name, (x1+6, y2-30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 1)
            cv2.putText(img, "STATUS: PRESENT", (x1+6, y2-6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(img, (x1, y2-35), (x2, y2), (0, 0, 255), cv2.FILLED)
            cv2.putText(img, "UNKNOWN", (x1+6, y2-6), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow('Smart Attendance Scanner', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()