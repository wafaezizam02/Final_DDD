import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
import time
from collections import deque

# --- HARDWARE IMPORTS ---
from gpiozero import LED, Buzzer
from luma.core.interface.serial import i2c
from luma.core.render import canvas
from luma.oled.device import ssd1306
import requests # Needed for IoT 

# ==========================================================
# 1. SETUP & LOAD MODELS / HARDWARE
# ==========================================================
# GPIO Setup
led = LED(24)
buzzer = Buzzer(18)

# OLED Setup (I2C)
serial = i2c(port=1, address=0x3C)
device = ssd1306(serial)

MODEL_PATH = 'face_landmarker.task'
SVM_MODEL_PATH = 'SVM_model/drowsiness_svm_model.pkl'
SCALER_PATH = 'SVM_model/scaler.pkl'

model = joblib.load(SVM_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# Landmark Indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [13, 14, 78, 308]
FOREHEAD, NOSE, CHIN = 10, 1, 152

# --- LOGIC VARIABLES ---
prediction_buffer = deque(maxlen=15)
EYE_CLOSED_WAIT = 2.0
YAWN_LIMIT = 2.5     
MAR_OVERRIDE_THRESHOLD = 0.5  
drowsy_start_time = None
yawn_start_time = None
alarm_active = False
telegram_warning_sent = False

# --- CALIBRATION ---
calibration_frames = 0
calibration_limit = 30 
base_ear = 0.0
eye_threshold = 0.25 

# Current metrics for OLED
current_metrics = {"ear": 0.0, "mar": 0.0, "pitch": 0.0}

# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def send_telegram_alert(status):
    """Sends a notification to Telegram when a critical alert occurs."""
    TOKEN = "8582627408:AAEQfK-G9gLe-knvgYyxpnRXXLLtSieYHZ0"      # Replace with your revoked/new token
    CHAT_ID = "842722898"      # Replace with your actual Chat ID
    MESSAGE = f"⚠️ CRITICAL ALERT: Driver status is {status}!"
    
    try:
        url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
        payload = {"chat_id": CHAT_ID, "text": MESSAGE}
        requests.post(url, data=payload, timeout=5)
    except Exception as e:
        print(f"Telegram Error: {e}")

def update_oled(text, ear, mar, pitch, danger=False):
    """
    Displays status and metrics. 
    danger=True inverts the screen (White background, Black text) 
    to simulate a 'color' warning on monochromatic OLEDs.
    """
    with canvas(device) as draw:
        bg_color = "white" if danger else "black"
        fill_color = "black" if danger else "white"
        
        if danger:
            draw.rectangle(device.bounding_box, outline="white", fill="white")

        # Header Status
        draw.text((5, 0), f"STATUS: {text}", fill=fill_color)
        draw.line((0, 13, 128, 13), fill=fill_color)

        # Metrics Display
        draw.text((5, 18), f"EAR:   {ear:.3f}", fill=fill_color)
        draw.text((5, 30), f"MAR:   {mar:.3f}", fill=fill_color)
        draw.text((5, 42), f"TILT:  {pitch:.3f}", fill=fill_color)

def enhance_low_light(image, gamma=1.5, run_heavy_denoise=False):
    """ Your complete 5-step image enhancement pipeline """
    # Step 1: Apply bilateral filter to reduce noise but keep edges
    img_denoised = cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=75)

    # Step 2: Apply gamma correction to brighten dark regions
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(img_denoised, table)

    # Step 3: Apply CLAHE on luminance channel (LAB space)
    lab = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    clahe_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # Step 4: Non-local means denoising (Bypassed by default on Pi CPU for speed optimization)
    if run_heavy_denoise:
        denoised = cv2.fastNlMeansDenoisingColored(clahe_img, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
    else:
        denoised = clahe_img

    # Step 5: Boost saturation to avoid grayscale look
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.add(s, 40)  # increase saturation
    hsv_boosted = cv2.merge((h, s, v))
    final = cv2.cvtColor(hsv_boosted, cv2.COLOR_HSV2BGR)

    return final

def calculate_features(landmarks):
    def get_ear(indices):
        p = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices]
        return (np.linalg.norm(p[1]-p[5]) + np.linalg.norm(p[2]-p[4])) / (2.0 * np.linalg.norm(p[0]-p[3]))
    
    ear = (get_ear(LEFT_EYE) + get_ear(RIGHT_EYE)) / 2.0
    m = [np.array([landmarks[i].x, landmarks[i].y]) for i in MOUTH]
    mar = np.linalg.norm(m[0]-m[1]) / np.linalg.norm(m[2]-m[3])
    
    h = landmarks[CHIN].y - landmarks[FOREHEAD].y
    pitch = (landmarks[CHIN].y - landmarks[NOSE].y) / h if h != 0 else 0
    return [ear, mar, pitch], mar 

# ==========================================================
# 3. MAIN LOOP
# ==========================================================
cap = cv2.VideoCapture(0) # Standard Pi camera index is usually 0
last_oled_update = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # Run the fully integrated 5-step preprocessing pipeline
    enhanced_frame = enhance_low_light(frame, gamma=1.5, run_heavy_denoise=False)
    
    # Convert optimized frame structure to RGB format for MediaPipe tracking
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB))
    result = detector.detect(mp_image)

    status_text = "SCANNING"
    color = (255, 255, 255)
    is_danger = False

    if result.face_landmarks:
        feats, raw_mar = calculate_features(result.face_landmarks[0])
        raw_ear, _, raw_pitch = feats
        
        # Save metrics for OLED
        current_metrics["ear"] = raw_ear
        current_metrics["mar"] = raw_mar
        current_metrics["pitch"] = raw_pitch
        
        if calibration_frames < calibration_limit:
            calibration_frames += 1
            base_ear += raw_ear
            status_text = "CALIBRATING..."
            color = (0, 255, 255)
        elif calibration_frames == calibration_limit:
            avg_ear = base_ear / calibration_limit
            eye_threshold = avg_ear * 0.75
            calibration_frames += 1

        feats_scaled = scaler.transform([feats])
        raw_pred = model.predict(feats_scaled)[0]
        
        if raw_mar > MAR_OVERRIDE_THRESHOLD:
            current_state = 1 
        else:
            current_state = raw_pred

        prediction_buffer.append(current_state)
        filtered_pred = max(set(prediction_buffer), key=prediction_buffer.count)

        # --- LOGIC FLOW + HARDWARE TRIGGERS ---
        if filtered_pred == 0:
            status_text = "ACTIVE"
            color = (0, 255, 0)
            drowsy_start_time = None
            yawn_start_time = None
            alarm_active = False 
            led.off()
            buzzer.off()

        elif filtered_pred == 1:
            status_text = "YAWN DETECTED"
            color = (0, 255, 255)
            drowsy_start_time = None 
            alarm_active = False 
            led.off()
            buzzer.off()
            if yawn_start_time is None: yawn_start_time = time.time()
            else:
                if (time.time() - yawn_start_time) >= YAWN_LIMIT:
                    status_text = "FATIGUE"
                    color = (0, 165, 255)

        elif filtered_pred == 2:
            if raw_ear < eye_threshold:
                status_text = "DROWSY WARNING"
                color = (0, 165, 255)
                yawn_start_time = None 

                # --- OPTIONAL TELEGRAM TRIGGER LINK ---
                # if not telegram_warning_sent:
                #     send_telegram_alert("DROWSY WARNING")
                #     telegram_warning_sent = True 

                if drowsy_start_time is None: drowsy_start_time = time.time()
                else:
                    if (time.time() - drowsy_start_time) >= EYE_CLOSED_WAIT:
                        status_text = "WAKE UP!"
                        color = (0, 0, 255)
                        is_danger = True  # Trigger OLED screen inversion
                        alarm_active = True
                        led.on()
                        buzzer.on()
            else:
                status_text = "ACTIVE (ADAPT)"
                color = (0, 255, 0)
                drowsy_start_time = None
                alarm_active = False
                led.off()
                buzzer.off()

    # --- OLED UPDATE (Throttled to 2Hz to prevent display latency) ---
    if time.time() - last_oled_update > 0.5:
        update_oled(
            status_text, 
            current_metrics["ear"], 
            current_metrics["mar"], 
            current_metrics["pitch"], 
            danger=is_danger
        )
        last_oled_update = time.time()

    # --- UI DISPLAY (CV2 Desktop Window Overlay) ---
    cv2.putText(frame, f"STATUS: {status_text}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"EAR: {current_metrics['ear']:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    # Note: cv2.imshow is commented out for headless deployments. Uncomment if a monitor is plugged into the Pi.
    # cv2.imshow('Driver Monitoring', frame)
    # if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
led.off()
buzzer.off()
cv2.destroyAllWindows()

## from CLAHE to CLAHE etc