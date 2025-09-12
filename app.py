from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import List, Dict, Optional
import asyncio
import aiohttp
import threading
import time
import cv2
import numpy as np
import base64
import logging
from contextlib import asynccontextmanager
from ultralytics import YOLO
import queue
import os
import gc

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('anomatrix.log')
    ]
)
logger = logging.getLogger(__name__)

class CameraInfo(BaseModel):
    cam_id: int
    rtsp: str
    
    @validator('rtsp')
    def validate_rtsp_url(cls, v):
        if not v or not (v.startswith('rtsp://') or v.startswith('rtmp://')):
            raise ValueError('Invalid RTSP/RTMP URL format')
        return v

class DetectionResult(BaseModel):
    camera_id: int
    status: str
    crowd_density: float
    activity_type: str
    threshold: float
    heatmap: str

camera_queue = queue.Queue()
detection_results: Dict[int, DetectionResult] = {}
start_time = time.time()
current_processing_camera = None
processing_thread = None
is_processing = False

CONFIG = {
    'backend_url': "http://drifters.runasp.net/api/Home/rtsp",
    'camera_refresh_interval': 30,
    'model_path': "models/best_yolov8x.pt",
    'max_reconnect_attempts': 3,
    'frame_buffer_size': 1,
    'processing_interval': 3,
    'detection_confidence_threshold': 0.5,
    'heatmap_decay_factor': 0.995,
    'opencv_timeout': 10000000,
    'processing_duration_per_camera': 30
}

ACTIVITY_THRESHOLDS = {
    "Creeping": {"threshold": 0.25, "confidence": 0.6},
    "crawling": {"threshold": 0.2, "confidence": 0.5},
    "crawling_with_weapon": {"threshold": 0.15, "confidence": 0.8},
    "crouching": {"threshold": 0.1, "confidence": 0.5},
    "crouching_with_weapon": {"threshold": 0.2, "confidence": 0.8},
    "cycling": {"threshold": 0.05, "confidence": 0.4},
    "motor_bike": {"threshold": 0.3, "confidence": 0.6},
    "walking": {"threshold": 0.05, "confidence": 0.4},
    "walking_with_weapon": {"threshold": 0.2, "confidence": 0.8},
    "fighting": {"threshold": 0.1, "confidence": 0.9},
    "standing": {"threshold": 0.3, "confidence": 0.4}
}

os.environ.update({
    'OPENCV_FFMPEG_CAPTURE_OPTIONS': (
        'rtsp_transport;tcp|'
        'rtsp_flags;prefer_tcp|'
        'stimeout;10000000|'
        'buffer_size;1024000|'
        'max_delay;500000|'
        'fflags;nobuffer|'
        'flags;low_delay|'
        'probesize;32|'
        'analyzeduration;1000000'
    ),
    'OPENCV_VIDEOIO_PRIORITY_FFMPEG': '1',
    'OPENCV_LOG_LEVEL': 'ERROR'
})

model = YOLO(CONFIG['model_path'], task="detect")
class_names = model.names

class SequentialCameraProcessor:
    def __init__(self):
        self.current_camera = None
        self.cap = None
        self.backSub = None
        self.heatmap = None
        self.prev_boxes = []
        self.standing_duration = {}
        self.frame_count = 0
        self.processing_start_time = None
        self.abnormal_threshold = 10
        self.proximity_threshold = 100
        self.crowd_density_threshold = 0.3
        
    def process_camera_queue(self):
        global current_processing_camera, is_processing
        
        while is_processing:
            try:
                try:
                    camera_info = camera_queue.get(timeout=5)
                    current_processing_camera = camera_info
                    logger.info(f"Starting to process camera {camera_info.cam_id}")
                except queue.Empty:
                    logger.debug("No cameras in queue, waiting...")
                    continue
                
                self._process_single_camera(camera_info)
                
                camera_queue.task_done()
                current_processing_camera = None
                
            except Exception as e:
                logger.error(f"Error in camera queue processing: {e}")
                time.sleep(1)
    
    def _process_single_camera(self, camera_info: CameraInfo):
        processing_duration = CONFIG['processing_duration_per_camera']
        start_time = time.time()
        
        self._reset_camera_state()
        self.processing_start_time = start_time
        
        self.cap = self._create_capture(camera_info.rtsp)
        if not self.cap:
            logger.error(f"Failed to create capture for camera {camera_info.cam_id}")
            return
        
        self.backSub = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        
        logger.info(f"Processing camera {camera_info.cam_id} for {processing_duration} seconds")
        
        consecutive_failures = 0
        max_consecutive_failures = 10
        
        while (time.time() - start_time) < processing_duration and is_processing:
            try:
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        logger.error(f"Too many consecutive failures for camera {camera_info.cam_id}")
                        break
                    time.sleep(0.1)
                    continue
                
                consecutive_failures = 0
                self.frame_count += 1
                
                if self.frame_count % CONFIG['processing_interval'] != 0:
                    continue
                
                if not self._validate_frame(frame):
                    continue
                
                try:
                    frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                except Exception as e:
                    logger.error(f"Error resizing frame: {e}")
                    continue
                
                self._process_frame(frame, camera_info.cam_id)
                
            except Exception as e:
                logger.error(f"Error processing frame for camera {camera_info.cam_id}: {e}")
                time.sleep(0.1)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        logger.info(f"Finished processing camera {camera_info.cam_id}")
    
    def _create_capture(self, rtsp_url: str) -> Optional[cv2.VideoCapture]:
        try:
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            
            if not cap.isOpened():
                return None
            
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 15)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('H', '2', '6', '4'))
            
            start_time = time.time()
            max_test_time = 5.0
            
            while time.time() - start_time < max_test_time:
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    logger.info(f"Successfully connected to RTSP stream: {rtsp_url}")
                    return cap
                time.sleep(0.1)
            
            cap.release()
            logger.warning(f"Test frame capture failed for {rtsp_url}")
            return None
            
        except Exception as e:
            logger.error(f"Error creating capture for {rtsp_url}: {e}")
            return None
    
    def _reset_camera_state(self):
        self.heatmap = None
        self.prev_boxes = []
        self.standing_duration = {}
        self.frame_count = 0
    
    def _validate_frame(self, frame) -> bool:
        if frame is None or frame.size == 0:
            return False
        
        try:
            height, width = frame.shape[:2]
            
            if height < 240 or width < 320:
                return False
            
            mean_val = np.mean(frame)
            if mean_val < 10 or mean_val > 245:
                return False
            
            std_val = np.std(frame)
            if std_val < 5:
                return False
            
            return True
        except Exception:
            return False
    
    def _process_frame(self, frame, camera_id: int):
        try:
            is_crowded, fg_mask, crowd_density = self._analyze_crowd_behavior(frame)
            self.heatmap = self._update_heatmap_with_decay(self.heatmap, fg_mask)
            
            try:
                results = model(frame, verbose=False, conf=CONFIG['detection_confidence_threshold'])
            except Exception as e:
                logger.error(f"YOLO detection failed for camera {camera_id}: {e}")
                return
            
            current_boxes = []
            detected_activities = []
            abnormal_activities = []
            current_time = time.time()
            
            for r in results:
                if r.boxes is None:
                    continue
                    
                for box in r.boxes:
                    try:
                        cls_id = int(box.cls)
                        if cls_id >= len(class_names):
                            continue
                            
                        class_label = class_names[cls_id]
                        confidence = float(box.conf)
                        
                        if confidence < CONFIG['detection_confidence_threshold']:
                            continue
                    
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        box_id = f"{box_center[0]}_{box_center[1]}"
                        
                        # Track standing duration
                        activity_duration = 0
                        if class_label == 'standing':
                            if box_id not in self.standing_duration:
                                self.standing_duration[box_id] = current_time
                            activity_duration = current_time - self.standing_duration[box_id]
                        else:
                            self.standing_duration.pop(box_id, None)
                        
                        current_boxes.append((x1, y1, x2, y2, class_label, confidence))
                        detected_activities.append(class_label)
                        
                        # Check for abnormal activity
                        sudden_movement = self._detect_sudden_movement(self.prev_boxes, current_boxes)
                        is_abnormal = self._is_activity_abnormal(
                            class_label, crowd_density, sudden_movement, activity_duration, confidence
                        )
                        
                        if is_abnormal:
                            abnormal_activities.append(class_label)
                            
                    except Exception as e:
                        logger.error(f"Error processing detection box: {e}")
                        continue
            
            self.prev_boxes = current_boxes.copy()
            
            # Generate results
            try:
                heatmap_b64 = self._generate_heatmap_base64()
                status = "abnormal" if abnormal_activities else "normal"
                primary_activity = abnormal_activities[0] if abnormal_activities else (
                    detected_activities[0] if detected_activities else "none"
                )
                threshold = ACTIVITY_THRESHOLDS.get(primary_activity, {}).get("threshold", 0.3)
                
                detection_results[camera_id] = DetectionResult(
                    camera_id=camera_id,
                    status=status,
                    crowd_density=round(crowd_density, 3),
                    activity_type=primary_activity,
                    threshold=round(threshold, 3),
                    heatmap=heatmap_b64
                )
                
            except Exception as e:
                logger.error(f"Error generating detection results for camera {camera_id}: {e}")
                
        except Exception as e:
            logger.error(f"Error in _process_frame for camera {camera_id}: {e}")
    
    def _analyze_crowd_behavior(self, frame):
        fg_mask = self.backSub.apply(frame)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        motion_pixels = cv2.countNonZero(fg_mask)
        total_pixels = frame.shape[0] * frame.shape[1]
        crowd_density = motion_pixels / total_pixels
        
        is_crowd = crowd_density > self.crowd_density_threshold
        
        return is_crowd, fg_mask, crowd_density

    def _update_heatmap_with_decay(self, hm, fg_mask):
        if hm is None:
            hm = np.zeros(fg_mask.shape, dtype=np.float32)

        hm *= CONFIG['heatmap_decay_factor']
        hm += fg_mask.astype(np.float32) / 255.0
        hm = np.clip(hm, 0, 10)
        
        return hm
    
    def _generate_heatmap_base64(self) -> str:
        if self.heatmap is None:
            return ""

        try:
            heatmap_normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
            heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)

            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 70]
            _, buffer = cv2.imencode('.jpg', heatmap_colored, encode_param)
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
            return heatmap_b64
        except Exception as e:
            logger.error(f"Error generating heatmap base64: {e}")
            return ""

    def _detect_sudden_movement(self, prev_boxes, current_boxes) -> bool:
        if not prev_boxes or not current_boxes:
            return False

        for curr_box in current_boxes:
            curr_center = ((curr_box[0] + curr_box[2]) // 2, (curr_box[1] + curr_box[3]) // 2)
            
            for prev_box in prev_boxes:
                prev_center = ((prev_box[0] + prev_box[2]) // 2, (prev_box[1] + prev_box[3]) // 2)
                
                distance = np.sqrt(
                    (prev_center[0] - curr_center[0]) ** 2 + 
                    (prev_center[1] - curr_center[1]) ** 2
                )
                
                if distance > self.proximity_threshold:
                    return True
        return False
    
    def _is_activity_abnormal(self, activity: str, crowd_density: float, sudden_movement: bool, 
                             activity_duration: float = 0, confidence: float = 0.5) -> bool:
        activity_config = ACTIVITY_THRESHOLDS.get(activity, {"threshold": 0.3, "confidence": 0.5})

        if confidence < activity_config["confidence"]:
            return False

        always_abnormal = {"fighting", "crawling_with_weapon", "crouching_with_weapon", "walking_with_weapon"}
        if activity in always_abnormal:
            return True

        if activity == "standing" and activity_duration > self.abnormal_threshold:
            return True

        if activity in {"standing", "walking"} and sudden_movement:
            return True

        threshold = activity_config["threshold"]
        return crowd_density > threshold

processor = SequentialCameraProcessor()

async def fetch_cameras_from_backend() -> List[CameraInfo]:
    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(CONFIG['backend_url']) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"Fetched {len(data)} cameras from backend")
                    cameras = []
                    for cam_data in data:
                        try:
                            camera = CameraInfo(cam_id=cam_data['id'], rtsp=cam_data['url'])
                            cameras.append(camera)
                        except Exception as e:
                            logger.warning(f"Invalid camera data: {cam_data}, error: {e}")
                    return cameras
                else:
                    logger.error(f"Failed to fetch cameras: HTTP {response.status}")
                    return []
    except asyncio.TimeoutError:
        logger.error("Timeout while fetching cameras from backend")
        return []
    except Exception as e:
        logger.error(f"Error fetching cameras from backend: {e}")
        return []

def populate_camera_queue(cameras: List[CameraInfo]):
    while not camera_queue.empty():
        try:
            camera_queue.get_nowait()
        except queue.Empty:
            break
    
    for camera in cameras:
        camera_queue.put(camera)
        logger.info(f"Added camera {camera.cam_id} to processing queue")

async def camera_refresh_task():
    while True:
        try:
            cameras = await fetch_cameras_from_backend()
            if cameras:
                populate_camera_queue(cameras)
            await asyncio.sleep(CONFIG['camera_refresh_interval'])
        except asyncio.CancelledError:
            logger.info("Camera refresh task cancelled")
            break
        except Exception as e:
            logger.error(f"Error in camera refresh task: {e}")
            await asyncio.sleep(CONFIG['camera_refresh_interval'])

def start_processing_thread():
    global processing_thread, is_processing
    
    is_processing = True
    processing_thread = threading.Thread(target=processor.process_camera_queue, daemon=True)
    processing_thread.start()
    logger.info("Started sequential camera processing thread")

def stop_processing_thread():
    global processing_thread, is_processing
    
    is_processing = False
    if processing_thread and processing_thread.is_alive():
        processing_thread.join(timeout=5)
    logger.info("Stopped sequential camera processing thread")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Anomatrix...")
    
    cameras = await fetch_cameras_from_backend()
    if cameras:
        populate_camera_queue(cameras)
    
    start_processing_thread()
    
    refresh_task = asyncio.create_task(camera_refresh_task())
    
    logger.info("API started successfully")
    
    yield
    
    logger.info("Shutting down...")
    refresh_task.cancel()
    stop_processing_thread()
    
    gc.collect()
    logger.info("Shutdown complete")

app = FastAPI(
    title="Anomatrix Sequential Processor", 
    version="2.1.0",
    description="Sequential Multi-Camera Anomaly Detection System",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {
        "message": "Anomatrix Sequential Processor", 
        "version": "2.1.0",
        "description": "Sequential Multi-Camera Anomaly Detection System"
    }

@app.get("/status")
async def get_status():
    """Get current processing status"""
    return {
        "queue_size": camera_queue.qsize(),
        "currently_processing": current_processing_camera.cam_id if current_processing_camera else None,
        "is_processing": is_processing,
        "total_detections": len(detection_results),
        "uptime_seconds": round(time.time() - start_time, 2)
    }

@app.get("/results", response_model=List[DetectionResult])
async def get_all_detections():
    return list(detection_results.values())

@app.get("/results/{camera_id}", response_model=DetectionResult)
async def get_camera_detection(camera_id: int):
    if camera_id not in detection_results:
        raise HTTPException(
            status_code=404, 
            detail=f"Camera {camera_id} not found or no detection data available"
        )
    return detection_results[camera_id]

@app.post("/refresh-cameras")
async def refresh_cameras_manually():
    try:
        cameras = await fetch_cameras_from_backend()
        if cameras:
            populate_camera_queue(cameras)
            return {
                "status": "success",
                "message": "Cameras refreshed successfully", 
                "camera_count": len(cameras),
                "queue_size": camera_queue.qsize()
            }
        else:
            return {
                "status": "warning",
                "message": "No cameras found or failed to fetch from backend", 
                "camera_count": 0
            }
    except Exception as e:
        logger.error(f"Error in manual camera refresh: {e}")
        raise HTTPException(status_code=500, detail="Failed to refresh cameras")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info",
        access_log=True
    )