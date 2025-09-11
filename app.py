from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import asyncio
import aiohttp
import threading
import time
import cv2
import numpy as np
import base64
import logging
from ultralytics import YOLO
import queue
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Anomatrix", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class CameraInfo(BaseModel):
    cam_id: int
    rtsp: str

class DetectionResult(BaseModel):
    cameraId: int
    status: str
    crowd_density: float
    activity_type: str
    threshold: float
    heatmap: str

os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|rtsp_flags;prefer_tcp|stimeout;5000000'
model = YOLO("models/best_yolov8x.pt", task="detect")
class_names = model.names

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

cameras_data: Dict[int, CameraInfo] = {}
camera_processors: Dict[int, 'CameraProcessor'] = {}
detection_results: Dict[int, DetectionResult] = {}
backend_url = "http://drifters.runasp.net/api/Home/rtsp"
camera_refresh_interval = 30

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
        if cap:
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
                        logger.error(f"Max reconnection attempts reached for {self.rtsp_url}")
                        break
                    time.sleep(self.reconnect_delay)
                    continue
                else:
                    logger.info(f"Successfully connected to RTSP stream: {self.rtsp_url}")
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
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()

class CameraProcessor:
    def __init__(self, camera_info: CameraInfo):
        self.camera_info = camera_info
        self.rtsp_capture = RTSPCapture(camera_info.rtsp)
        self.backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        self.heatmap = None
        self.prev_boxes = []
        self.standing_duration = {}
        self.running = False
        self.thread = None
        
        self.abnormal_threshold = 10
        self.proximity_threshold = 100
        self.crowd_density_threshold = 0.3
        
    def start(self):
        if not self.rtsp_capture.start():
            logger.error(f"Failed to start RTSP capture for camera {self.camera_info.cam_id}")
            return False
            
        self.running = True
        self.thread = threading.Thread(target=self._process_frames, daemon=True)
        self.thread.start()
        logger.info(f"Started processing camera {self.camera_info.cam_id}")
        return True
        
    def stop(self):
        self.running = False
        self.rtsp_capture.stop()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        logger.info(f"Stopped processing camera {self.camera_info.cam_id}")
        
    def _process_frames(self):
        frame_count = 0
        
        while self.running:
            try:
                frame = self.rtsp_capture.get_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                    
                frame_count += 1
                if frame_count % 2 != 0:
                    continue
                    
                frame = cv2.resize(frame, (1280, 720))
                
                is_crowded, fg_mask, crowd_density = self._analyze_crowd_behavior(frame)
                self.heatmap = self._update_heatmap(self.heatmap, fg_mask)
                
                results = model(frame, verbose=False)
                current_boxes = []
                detected_activities = []
                abnormal_activities = []
                
                current_time = time.time()
                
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
                            if box_id not in self.standing_duration:
                                self.standing_duration[box_id] = current_time
                            activity_duration = current_time - self.standing_duration[box_id]
                        else:
                            self.standing_duration.pop(box_id, None)
                        
                        current_boxes.append((x1, y1, x2, y2, class_label))
                        detected_activities.append(class_label)
                        
                        sudden_movement = self._detect_sudden_movement(self.prev_boxes, current_boxes)
                        is_abnormal = self._is_activity_abnormal(class_label, crowd_density, sudden_movement, activity_duration)
                        
                        if is_abnormal:
                            abnormal_activities.append(class_label)
                
                self.prev_boxes = current_boxes.copy()
                
                heatmap_b64 = self._generate_heatmap_base64()
                
                status = "abnormal" if abnormal_activities else "normal"
                primary_activity = abnormal_activities[0] if abnormal_activities else (detected_activities[0] if detected_activities else "none")
                threshold = activity_thresholds.get(primary_activity, 0.3)
                
                detection_results[self.camera_info.cam_id] = DetectionResult(
                    cameraId=self.camera_info.cam_id,
                    status=status,
                    crowd_density=round(crowd_density, 3),
                    activity_type=primary_activity,
                    threshold=threshold,
                    heatmap=heatmap_b64
                )
                
            except Exception as e:
                logger.error(f"Error processing frame for camera {self.camera_info.cam_id}: {e}")
                time.sleep(1)
    
    def _analyze_crowd_behavior(self, frame):
        fg_mask = self.backSub.apply(frame)
        
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        motion_pixels = cv2.countNonZero(fg_mask)
        total_pixels = frame.shape[0] * frame.shape[1]
        crowd_density = motion_pixels / total_pixels
        
        is_crowd = crowd_density > self.crowd_density_threshold
        
        return is_crowd, fg_mask, crowd_density
    
    def _update_heatmap(self, hm, fg_mask):
        if hm is None:
            hm = np.zeros(fg_mask.shape, dtype=np.float32)
        hm += fg_mask.astype(np.float32) / 255.0
        return hm
    
    def _generate_heatmap_base64(self):
        if self.heatmap is None:
            return ""
            
        try:
            heatmap_normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
            heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)
            
            _, buffer = cv2.imencode('.jpg', heatmap_colored)
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
            return heatmap_b64
        except Exception as e:
            logger.error(f"Error generating heatmap base64 for camera {self.camera_info.cam_id}: {e}")
            return ""
    
    def _detect_sudden_movement(self, prev_boxes, current_boxes):
        if not prev_boxes or not current_boxes:
            return False
            
        min_boxes = min(len(prev_boxes), len(current_boxes))
        
        for i in range(min_boxes):
            pre_box = prev_boxes[i]
            curr_box = current_boxes[i]
            
            pre_center = ((pre_box[0] + pre_box[2]) // 2, (pre_box[1] + pre_box[3]) // 2)
            curr_center = ((curr_box[0] + curr_box[2]) // 2, (curr_box[1] + curr_box[3]) // 2)
            
            distance = np.sqrt((pre_center[0] - curr_center[0]) ** 2 + (pre_center[1] - curr_center[1]) ** 2)
            if distance > self.proximity_threshold:
                return True
        return False
    
    def _is_activity_abnormal(self, activity, crowd_density, sudden_movement, activity_duration=0):
        always_abnormal_activities = {"fighting", "robbery", "crawling_with_weapon", "crouching_with_weapon", "walking_with_weapon", "armed"}
        if activity in always_abnormal_activities:
            return True
        
        if activity == "standing" and activity_duration > self.abnormal_threshold:
            return True
        
        if activity in {"standing", "walking"} and sudden_movement:
            return True
        
        threshold = activity_thresholds.get(activity, 0.3)
        return crowd_density > threshold

async def fetch_cameras_from_backend():
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(backend_url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"Fetched {len(data)} cameras from backend")
                    return [CameraInfo(cam_id=cam['cam_id'], rtsp=cam['rtsp']) for cam in data]
                else:
                    logger.error(f"Failed to fetch cameras: HTTP {response.status}")
                    return []
    except Exception as e:
        logger.error(f"Error fetching cameras from backend: {e}")
        return []

def update_cameras(new_cameras: List[CameraInfo]):
    global cameras_data, camera_processors
    
    new_camera_ids = {cam.cam_id for cam in new_cameras}
    current_camera_ids = set(cameras_data.keys())
    
    removed_cameras = current_camera_ids - new_camera_ids
    for cam_id in removed_cameras:
        if cam_id in camera_processors:
            camera_processors[cam_id].stop()
            del camera_processors[cam_id]
        if cam_id in cameras_data:
            del cameras_data[cam_id]
        if cam_id in detection_results:
            del detection_results[cam_id]
        logger.info(f"Removed camera {cam_id}")
    
    added_cameras = new_camera_ids - current_camera_ids
    for camera in new_cameras:
        if camera.cam_id in added_cameras:
            cameras_data[camera.cam_id] = camera
            processor = CameraProcessor(camera)
            if processor.start():
                camera_processors[camera.cam_id] = processor
                logger.info(f"Added camera {camera.cam_id}")
            else:
                logger.error(f"Failed to start camera {camera.cam_id}")
        elif camera.cam_id in current_camera_ids:
            if cameras_data[camera.cam_id].rtsp != camera.rtsp:
                if camera.cam_id in camera_processors:
                    camera_processors[camera.cam_id].stop()
                    del camera_processors[camera.cam_id]
                
                cameras_data[camera.cam_id] = camera
                processor = CameraProcessor(camera)
                if processor.start():
                    camera_processors[camera.cam_id] = processor
                    logger.info(f"Updated camera {camera.cam_id} with new RTSP URL")

async def camera_refresh_task():
    while True:
        try:
            new_cameras = await fetch_cameras_from_backend()
            if new_cameras:
                update_cameras(new_cameras)
            await asyncio.sleep(camera_refresh_interval)
        except Exception as e:
            logger.error(f"Error in camera refresh task: {e}")
            await asyncio.sleep(camera_refresh_interval)

@app.on_event("startup")
async def startup_event():
    logger.info("Starting Multi-Camera Detection API...")
    
    cameras = await fetch_cameras_from_backend()
    if cameras:
        update_cameras(cameras)
    
    asyncio.create_task(camera_refresh_task())
    
    logger.info("API started successfully")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down...")
    for processor in camera_processors.values():
        processor.stop()
    logger.info("Shutdown complete")

@app.get("/")
async def root():
    return {"message": "Multi-Camera Detection API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "active_cameras": len(camera_processors),
        "total_detections": len(detection_results)
    }

@app.get("/cameras")
async def get_cameras():
    return list(cameras_data.values())

@app.get("/resuts", response_model=List[DetectionResult])
async def get_all_detections():
    return list(detection_results.values())

@app.get("/results/{camera_id}", response_model=DetectionResult)
async def get_camera_detection(camera_id: int):
    if camera_id not in detection_results:
        raise HTTPException(status_code=404, detail="Camera not found or no detection data available")
    return detection_results[camera_id]

@app.post("/refresh-cameras")
async def refresh_cameras_manually():
    cameras = await fetch_cameras_from_backend()
    if cameras:
        update_cameras(cameras)
        return {"message": "Cameras refreshed successfully", "camera_count": len(cameras)}
    else:
        return {"message": "No cameras found or failed to fetch from backend", "camera_count": 0}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)