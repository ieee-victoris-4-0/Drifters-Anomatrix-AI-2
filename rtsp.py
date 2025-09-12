from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque
import time
import datetime
from datetime import datetime
import os
import threading
import queue

os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|rtsp_flags;prefer_tcp|stimeout;5000000'

model = YOLO("models\best_yolov8_improved.pt", task="detect")
class_names = model.names

colors = {
    "Creeping": {"normal": (0, 255, 0), "abnormal": (0, 165, 255)},
    "crawling": {"normal": (255, 0, 0), "abnormal": (0, 0, 255)},
    "crawling_with_weapon": {"normal": (255, 255, 0), "abnormal": (0, 0, 255)},
    "crouching": {"normal": (128, 0, 128), "abnormal": (0, 0, 255)},
    "crouching_with_weapon": {"normal": (0, 255, 255), "abnormal": (0, 0, 255)},
    "cycling": {"normal": (255, 165, 0), "abnormal": (0, 0, 255)},
    "motor_bike": {"normal": (0, 128, 255), "abnormal": (0, 0, 255)},
    "walking": {"normal": (128, 128, 128), "abnormal": (0, 0, 255)},
    "walking_with_weapon": {"normal": (0, 255, 128), "abnormal": (0, 0, 255)},
    "standing": {"normal": (200, 200, 200), "abnormal": (0, 0, 255)},
    "fighting": {"normal": (255, 0, 255), "abnormal": (0, 0, 255)},
    "robbery": {"normal": (128, 255, 128), "abnormal": (0, 0, 255)},
    "armed": {"normal": (255, 128, 128), "abnormal": (0, 0, 255)},
    "lying_down": {"normal": (64, 128, 255), "abnormal": (0, 0, 255)}
}

# Config
motion_history = deque(maxlen=30)
standing_duration = {}
abnormal_threshold = 10
gathering_threshold = 3
proximity_threshold = 100
motion_threshold = 2000
crowd_density_threshold = 0.3

activity_thresholds = {
    "Creeping": 0.25,
    "crawling": 0.2,
    "crawling_with_weapon": 0.15,
    "crouching": 0.1,
    "crouching_with_weapon": 0.2,
    "cycling": 0.05,
    "motor_bike": 0.3,
    "walking": 0.05,
    "walking_with_weapon": 0.2
}

ALERT_SETTING = {
    "fighting": {"frequency": 2500, "duration": 1000}, 
    "robbery": {"frequency": 3000, "duration": 1500},
    "armed": {"frequency": 3500, "duration": 2000},
    "crawling_with_weapon": {"frequency": 4000, "duration": 2000},
    "crouching_with_weapon": {"frequency": 4000, "duration": 1500}
}

last_alert_time = 0
ALERT_COOLDOWN = 2

class RTSPCapture:
    def __init__(self, rtsp_url, max_buffer_size=1):
        self.rtsp_url = rtsp_url
        self.frame_queue = queue.Queue(maxsize=max_buffer_size)
        self.cap = None
        self.thread = None
        self.running = False
        self.reconnect_delay = 2
        self.max_reconnect_attempts = 5
        
    def _create_capture(self):
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 25) 
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap
        cap.release()
        return None
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.thread.start()
        return True
        
    def _capture_frames(self):
        reconnect_count = 0
        
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                self.cap = self._create_capture()
                
                if self.cap is None:
                    reconnect_count += 1
                    if reconnect_count >= self.max_reconnect_attempts:
                        print("Max reconnection attempts reached. Stoped.")
                        break
                    time.sleep(self.reconnect_delay)
                    continue
                else:
                    print("Successfully connected to RTSP stream")
                    reconnect_count = 0
                    
            ret, frame = self.cap.read()
            if ret and frame is not None:
                try:
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self.frame_queue.put(frame, timeout=0.1)
                except queue.Full:
                    pass
            else:
                print("Failed to read frame, attempting reconnection...")
                if self.cap:
                    self.cap.release()
                    self.cap = None
                time.sleep(1)
                
    def get_frame(self):
        try:
            return self.frame_queue.get(timeout=1.0)
        except queue.Empty:
            return None
            
    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        if self.cap:
            self.cap.release()

def create_directories():
    directories = ["outputs", "abnormal_frames", "heatmaps"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def trigger_alert(activity_type):
    global last_alert_time
    current_time = time.time()

    if (activity_type in ALERT_SETTING and
        current_time - last_alert_time >= ALERT_COOLDOWN):

        last_alert_time = current_time
        with open("abnormal_activity_log.txt", "a") as f:
            timestamp = datetime.fromtimestamp(current_time).strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"{timestamp} - ALERT: Abnormal {activity_type} detected\n")
        
        print(f"ALERT: Abnormal {activity_type} detected at {timestamp}")

def calculate_distance(point1, point2):
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

def analyze_crowd_behavior(frame):
    fgMask = backSub.apply(frame)
    
    kernel = np.ones((5, 5), np.uint8)
    fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
    fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel)
    
    motion_pixels = cv2.countNonZero(fgMask)
    total_pixels = frame.shape[0] * frame.shape[1]
    crowd_density_c = motion_pixels / total_pixels
    
    is_crowd = crowd_density_c > crowd_density_threshold
    
    return is_crowd, fgMask, crowd_density_c

def is_activity_abnormal(activity, crowd_density_c, sudden_movement_s, activity_duration=0):
    always_abnormal_activities = {"fighting", "robbery", "crawling_with_weapon", "crouching_with_weapon", "walking_with_weapon"}
    if activity in always_abnormal_activities:
        return True
    
    if activity == "standing" and activity_duration > abnormal_threshold:
        return True
    
    if activity in {"standing", "walking"} and sudden_movement_s:
        return True
    
    threshold = activity_thresholds.get(activity, 0.3)
    return crowd_density_c > threshold

def detect_sudden_movement(prev_boxes_p, current_boxes_c):
    if not prev_boxes_p or not current_boxes_c:
        return False
        
    min_boxes = min(len(prev_boxes_p), len(current_boxes_c))
    
    for i in range(min_boxes):
        pre_box = prev_boxes_p[i]
        curr_box = current_boxes_c[i]
        
        pre_center = ((pre_box[0] + pre_box[2]) // 2, (pre_box[1] + pre_box[3]) // 2)
        curr_center = ((curr_box[0] + curr_box[2]) // 2, (curr_box[1] + curr_box[3]) // 2)
        
        distance = calculate_distance(pre_center, curr_center)
        if distance > proximity_threshold:
            return True
    return False

def save_abnormal_frame(frame, activity):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join("abnormal_frames", f"abnormal_{activity}_{timestamp}.jpg")
    cv2.imwrite(filename, frame)

def save_heatmap(hm, timestamp=None):
    if hm is None:
        return
        
    heatmap_normalized = cv2.normalize(hm, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)
    
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    filename = os.path.join("heatmaps", f"heatmap_{timestamp}.jpg")
    cv2.imwrite(filename, heatmap_colored)

def update_heatmap(hm, fg_mask_f):
    if hm is None:
        hm = np.zeros(fg_mask_f.shape, dtype=np.float32)
    hm += fg_mask_f.astype(np.float32) / 255.0
    return hm

def main():
    global backSub, heatmap, prev_boxes
    
    create_directories()
    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    
    rtsp_url = "rtsp://192.168.1.8:8080/h264.sdp"
    
    rtsp_capture = RTSPCapture(rtsp_url)
    if not rtsp_capture.start():
        print("Failed to start RTSP capture")
        return
    
    frame_width, frame_height = 1280, 720
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_video_path = os.path.join("outputs", f"detection_output_{timestamp}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, 25.0, (frame_width, frame_height))
    
    count = 0
    prev_boxes = []
    heatmap = None
    last_heatmap_time = time.time()
    heatmap_interval = 30
        
    try:
        while True:
            frame = rtsp_capture.get_frame()
            if frame is None:
                print("No frame received..")
                time.sleep(0.1)
                continue
                
            count += 1
            if count % 2 != 0:
                continue
                
            frame = cv2.resize(frame, (frame_width, frame_height))
            
            is_crowded, fg_mask, crowd_density = analyze_crowd_behavior(frame)
            heatmap = update_heatmap(heatmap, fg_mask)
            
            current_time = time.time()
            if current_time - last_heatmap_time > heatmap_interval:
                save_heatmap(heatmap)
                last_heatmap_time = current_time
            
            results = model(frame, verbose=False)
            current_boxes = []
            abnormal_activities = []
            
            for r in results:
                boxes = r.boxes
                if boxes is None:
                    continue
                    
                for box in boxes:
                    cls_id = int(box.cls)
                    if cls_id >= len(class_names):
                        continue
                        
                    class_label = class_names[cls_id]
                    confidence = float(box.conf)
                    
                    if confidence < 0.5:
                        continue
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    box_id = f"{box_center[0]}_{box_center[1]}"
                    
                    activity_duration = 0
                    if class_label == 'standing':
                        if box_id not in standing_duration:
                            standing_duration[box_id] = current_time
                        activity_duration = current_time - standing_duration[box_id]
                    else:
                        standing_duration.pop(box_id, None)
                    
                    current_boxes.append((x1, y1, x2, y2, class_label))
            
            sudden_movement = detect_sudden_movement(prev_boxes, current_boxes)
            
            for box_data in current_boxes:
                x1, y1, x2, y2, class_label = box_data
                box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                box_id = f"{box_center[0]}_{box_center[1]}"
                
                if class_label == 'standing' and box_id in standing_duration:
                    activity_duration = current_time - standing_duration[box_id]
                else:
                    activity_duration = 0
                
                is_abnormal = is_activity_abnormal(class_label, crowd_density, sudden_movement, activity_duration)
                
                color = colors.get(class_label, {"normal": (255, 255, 255), "abnormal": (0, 0, 255)})
                draw_color = color["abnormal"] if is_abnormal else color["normal"]
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 2)
                
                status = "ABNORMAL" if is_abnormal else "NORMAL"
                if class_label == 'standing' and activity_duration > 0:
                    display_label = f"{class_label} ({activity_duration:.1f}s) - {status}"
                else:
                    display_label = f"{class_label} - {status}"
                
                cv2.putText(frame, display_label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_color, 2)
                
                if is_abnormal:
                    abnormal_activities.append(class_label)
                    save_abnormal_frame(frame, class_label)
                    
                    if class_label in ALERT_SETTING:
                        trigger_alert(class_label)
            
            prev_boxes = current_boxes.copy()
            
            num_detections = len(current_boxes)
            density_text = f"Motion Density: {crowd_density:.3f}"
            detection_text = f"Detections: {num_detections}"
            
            cv2.putText(frame, density_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, detection_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            overall_status = "ABNORMAL DETECTED" if abnormal_activities else "NORMAL"
            status_color = (0, 0, 255) if overall_status == "ABNORMAL DETECTED" else (0, 255, 0)
            cv2.putText(frame, overall_status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            
            out.write(frame)
            cv2.imshow("Anomatrix", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStopping")
    
    finally:
        if heatmap is not None:
            save_heatmap(heatmap, "final")
        
        rtsp_capture.stop()
        out.release()
        cv2.destroyAllWindows()
        print(f"Video saved at: {output_video_path}")

if __name__ == "__main__":
    main()