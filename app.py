import streamlit as st
from ultralytics import YOLO
import cv2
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

# 2. Sidebar Controls
st.sidebar.header("Settings")
conf_threshold = st.sidebar.slider("Model Confidence", 0.1, 1.0, 0.5)
source = st.sidebar.selectbox("Input Source", ("Image", "Video/Webcam"))

# 3. The Inference & Logic Function
def process_frame(frame):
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
        elif (has_helmet and not has_vest) or (not has_helmet and has_vest):
            color = (0, 255, 255)
            label = f"Person {i+1}: WARNING"
        else:
            color = (0, 0, 255)
            label = f"Person {i+1}: VIOLATION"
        
        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
        cv2.putText(frame, label, (px1, py1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        if not has_helmet: violations.append(f"Person {i+1} missing HELMET")
        if not has_vest: violations.append(f"Person {i+1} missing VEST")

    if smokers:
        violations.append(f"🔥 {len(smokers)} SMOKING VIOLATION(S)!")
        
    return frame, violations, len(people)

# 4. UI Layout
col1, col2 = st.columns([3, 1])

with col1:
    st_frame = st.empty()

with col2:
    st.subheader("Live Status")
    metric_people = st.metric("People on Site", 0)
    metric_alerts = st.metric("Active Violations", 0, delta_color="inverse")
    alert_placeholder = st.container()

# 5. Running the App
if source == "Image":
    img_file = st.sidebar.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'])
    if img_file:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        processed_img, alerts, p_count = process_frame(img)
        
        st_frame.image(processed_img, channels="BGR")
        metric_people.metric("People on Site", p_count)
        metric_alerts.metric("Active Violations", len(alerts))
        
        with alert_placeholder:
            for a in alerts: st.error(a)

else:
    video_file = st.sidebar.file_uploader("Upload Video", type=['mp4', 'mov', 'avi'])
    
    if video_file is not None:
        # 1. Create a temporary file to store the video
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(video_file.read())
        tfile.close() # Close it so OpenCV can open it

        # 2. Open the video using the temp file path
        cap = cv2.VideoCapture(tfile.name)
        st_frame = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Apply your process_frame function from earlier
            processed_frame, alerts, p_count = process_frame(frame)
            
            # Display in Streamlit
            st_frame.image(processed_frame, channels="BGR")
            
            # Update metrics (optional)
            metric_people.metric("People on Site", p_count)
            metric_alerts.metric("Active Violations", len(alerts))

        cap.release()
        os.unlink(tfile.name) # Clean up the temp file after processing
    else:
        st.info("Please upload a video file to begin.")