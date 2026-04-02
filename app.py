import streamlit as st
from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np
import os
import tempfile

# 1. Page Config & Model Loading
st.set_page_config(page_title="PPE Safety Monitor", layout="wide")
st.title("🚧 Real-Time Safety Violation Monitor")

@st.cache_resource
def load_model():
    return YOLO('./runs/detect/train/weights/best.pt') # 4-class model: person, helmet, vest, smoking

model = load_model()


# The Inference & Logic Function
def safety_logic(frame, conf_threshold):
    results = model.predict(frame, conf=conf_threshold, verbose=False)[0]
    boxes = results.boxes.cpu().numpy()
    
    # Extract by class
    helmets = [b for b in boxes if int(b.cls.item()) == 0]
    vests = [b for b in boxes if int(b.cls.item()) == 1]
    people = [b for b in boxes if int(b.cls.item()) == 2]
    smokers = [b for b in boxes if int(b.cls.item()) == 3]
    
    violations = []
    
    for i, p in enumerate(people):
        px1, py1, px2, py2 = p.xyxy[0].astype(int)
        has_helmet, has_vest = False, False

        # Overlap Logic
        for h in helmets:
            hx1, hy1, hx2, hy2 = h.xyxy[0]
            if px1 < (hx1+hx2)/2 < px2 and py1 < (hy1+hy2)/2 < py2:
                has_helmet = True; break
        for v in vests:
            vx1, vy1, vx2, vy2 = v.xyxy[0]
            if px1 < (vx1+vx2)/2 < px2 and py1 < (vy1+vy2)/2 < py2:
                has_vest = True; break

        # Visual Feedback
        if has_helmet and has_vest:
            color = (0, 255, 0)
            label = f"Person {i+1}: COMPLIANT"
        elif has_helmet and not has_vest:
            color = (0, 255, 255)
            label = f"Person {i+1}: NO VEST"
        elif not has_helmet and has_vest:
            color = (0, 255, 255)
            label = f"Person {i+1}: NO HELMET"
        else:
            color = (0, 0, 255)
            label = f"Person {i+1}: VIOLATION"
        
        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
        cv2.putText(frame, label, (px1, py1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        if not has_helmet:
            violations.append(f"Person {i+1} missing HELMET")
        if not has_vest:
            violations.append(f"Person {i+1} missing VEST")

    if smokers:
        for s in smokers:
            sx1, sy1, sx2, sy2 = s.xyxy[0].astype(int)
            cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 255), 2)
            cv2.putText(frame, "SMOKING", (sx1, sy1), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        violations.append(f"🔥 {len(smokers)} SMOKING VIOLATION(S)!")
        
    return frame, violations, len(people)


# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Image", "Video", "Webcam"])
conf_val = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.4)

if page == "Image":
    st.header("📸 Image Safety Analysis")
    img_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])
    
    if img_file:
        img = Image.open(img_file)
        img_array = np.array(img)
        # Convert RGB to BGR for OpenCV processing
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        processed, alerts, num_people = safety_logic(img_bgr, conf_val)
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.image(processed, channels="BGR")
        with col2:
            st.subheader("Results")
            metric_people = st.metric("People on Site", 0)
            metric_alerts = st.metric("Active Violations", 0, delta_color="inverse")
            alert_placeholder = st.container()
            metric_people.metric("People on Site", num_people)
            metric_alerts.metric("Active Violations", len(alerts))
            if not alerts:
                st.success("All CLEAR")
            with alert_placeholder:
                for a in alerts:
                    st.error(a)

elif page == "Video":
    st.header("🎥 Video Safety Analysis")
    video_file = st.file_uploader("Upload a video...", type=["mp4", "mov", "avi"])
    
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        
        cap = cv2.VideoCapture(tfile.name)

        col1, col2 = st.columns([3, 1])
        with col1:
            st_frame = st.empty()
        with col2:
            alert_box = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: 
                break
            
            processed, alerts, num_people = safety_logic(frame, conf_val)
            st_frame.image(processed, channels="BGR")
            
            with alert_box.container():
                st.subheader("Results")
                metric_people = st.metric("People on Site", 0)
                metric_alerts = st.metric("Active Violations", 0, delta_color="inverse")
                metric_people.metric("People on Site", num_people)
                metric_alerts.metric("Active Violations", len(alerts))
                if alerts:
                    for a in alerts:
                        alert_error = st.error(a)
                else: 
                    alert_success = st.success("No Violations")
                alert_error = st.empty()
                alert_success = st.empty()
        
        cap.release()
        os.unlink(tfile.name)

elif page == "Webcam":
    st.header("🛡️ Live PPE Monitor")
    run = st.checkbox('Start Webcam')

    col1, col2 = st.columns([3, 1])
    with col1:
        st_frame = st.empty()
    with col2:
        alert_box = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            processed, alerts, num_people = safety_logic(frame, conf_val)
            st_frame.image(processed, channels="BGR")
            
            with alert_box.container():
                st.subheader("Results")
                metric_people = st.metric("People on Site", 0)
                metric_alerts = st.metric("Active Violations", 0, delta_color="inverse")
                metric_people.metric("People on Site", num_people)
                metric_alerts.metric("Active Violations", len(alerts))
                if alerts:
                    for a in alerts:
                        alert_error = st.error(a)
                else: 
                    alert_success = st.success("No Violations")
                alert_error = st.empty()
                alert_success = st.empty()

        cap.release()