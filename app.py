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

class SystemStats(BaseModel):
    active_cameras: int
    total_detections: int
    system_memory_mb: float
    uptime_seconds: float
    average_fps: float

cameras_data: Dict[int, CameraInfo] = {}
camera_processors: Dict[int, 'CameraProcessor'] = {}
detection_results: Dict[int, DetectionResult] = {}
start_time = time.time()

CONFIG = {
    'backend_url': "http://drifters.runasp.net/api/Home/rtsp",
    'camera_refresh_interval': 30,
    'model_path': "models/best_yolov8x.pt",
    'max_reconnect_attempts': 5,
    'frame_buffer_size': 1,
    'processing_interval': 3,
    'detection_confidence_threshold': 0.5,
    'heatmap_decay_factor': 0.995,
    'opencv_timeout': 10000000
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

class RTSPCapture:
    def __init__(self, rtsp_url: str, max_buffer_size: int = None):
        self.rtsp_url = rtsp_url
        self.max_buffer_size = max_buffer_size or CONFIG['frame_buffer_size']
        self.frame_queue = queue.Queue(maxsize=self.max_buffer_size)
        self.cap = None
        self.thread = None
        self.running = False
        self.reconnect_delay = 2
        self.max_reconnect_attempts = CONFIG['max_reconnect_attempts']
        self.last_frame_time = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
        self.consecutive_errors = 0
        self.max_consecutive_errors = 10
        self.error_backoff = 1
        self.max_error_backoff = 30
        
    def _create_capture(self) -> Optional[cv2.VideoCapture]:
        try:
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            
            if not cap.isOpened():
                return None
            
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 15)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('H', '2', '6', '4'))
            
            # Test frame capture
            start_time = time.time()
            max_test_time = 5.0
            
            while time.time() - start_time < max_test_time:
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    logger.info(f"Successfully connected to RTSP stream: {self.rtsp_url}")
                    return cap
                time.sleep(0.1)
            
            cap.release()
            logger.warning(f"Test frame capture failed for {self.rtsp_url}")
            return None
            
        except Exception as e:
            logger.error(f"Error creating capture for {self.rtsp_url}: {e}")
            return None
        
    def start(self) -> bool:
        if self.running:
            return True
            
        self.running = True
        self.thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.thread.start()
        
        # Wait for connection with timeout
        timeout = 10
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if not self.frame_queue.empty() or (self.cap and self.cap.isOpened()):
                return True
            time.sleep(0.5)
        
        logger.error(f"Failed to establish connection within {timeout} seconds for {self.rtsp_url}")
        return False
        
    def _capture_frames(self):
        reconnect_count = 0
        
        while self.running:
            try:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = self._create_capture()
                    
                    if self.cap is None:
                        reconnect_count += 1
                        if reconnect_count >= self.max_reconnect_attempts:
                            logger.error(f"Max reconnection attempts reached for {self.rtsp_url}")
                            break
                        
                        sleep_time = min(self.reconnect_delay * (2 ** (reconnect_count - 1)), 30)
                        logger.warning(f"Reconnection attempt {reconnect_count}/{self.max_reconnect_attempts} in {sleep_time}s for {self.rtsp_url}")
                        time.sleep(sleep_time)
                        continue
                    else:
                        reconnect_count = 0
                        self.consecutive_errors = 0
                        self.error_backoff = 1
                
                ret, frame = self.cap.read()
                
                if ret and frame is not None and frame.size > 0:
                    if self._is_frame_valid(frame):
                        current_time = time.time()
                        self.last_frame_time = current_time
                        self.fps_counter += 1
                        
                        # remove old frames
                        while not self.frame_queue.empty():
                            try:
                                self.frame_queue.get_nowait()
                            except queue.Empty:
                                break
                        
                        try:
                            self.frame_queue.put(frame, timeout=0.1)
                            self.consecutive_errors = 0
                            self.error_backoff = 1
                        except queue.Full:
                            pass
                    else:
                        logger.warning(f"Invalid frame detected from {self.rtsp_url}")
                        self._handle_frame_error()
                else:
                    logger.warning(f"Failed to read frame from {self.rtsp_url}")
                    self._handle_frame_error()
                    
            except Exception as e:
                logger.error(f"Error in capture thread for {self.rtsp_url}: {e}")
                self._handle_frame_error()
                
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def _is_frame_valid(self, frame) -> bool:
        if frame is None or frame.size == 0:
            return False
        
        height, width = frame.shape[:2]
        if height < 100 or width < 100 or height > 4000 or width > 4000:
            return False
        
        mean_val = np.mean(frame)
        if mean_val < 5 or mean_val > 250:
            return False
        
        return True
    
    def _handle_frame_error(self):
        self.consecutive_errors += 1

        if self.consecutive_errors >= self.max_consecutive_errors:
            logger.error(f"Too many consecutive errors for {self.rtsp_url}, resetting connection")
            if self.cap:
                self.cap.release()
                self.cap = None
            self.consecutive_errors = 0
            time.sleep(self.error_backoff)
            self.error_backoff = min(self.error_backoff * 2, self.max_error_backoff)
        else:
            time.sleep(0.1)
            
    def get_frame(self, timeout: float = 2.0):
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            logger.debug(f"Frame queue empty for {self.rtsp_url}")
            return None
    
    def get_fps(self) -> float:
        current_time = time.time()
        elapsed = current_time - self.fps_start_time
        if elapsed >= 1.0:
            fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_start_time = current_time
            return fps
        return 0.0
    
    def is_healthy(self) -> bool:
        current_time = time.time()
        return (current_time - self.last_frame_time) < 10.0
            
    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        if self.cap:
            self.cap.release()
            self.cap = None
        
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

class CameraProcessor:
    def __init__(self, camera_info: CameraInfo):
        self.camera_info = camera_info
        self.rtsp_capture = RTSPCapture(camera_info.rtsp)
        self.backSub = cv2.createBackgroundSubtractorMOG2(
            history=500, 
            varThreshold=16, 
            detectShadows=True
        )
        self.heatmap = None
        self.prev_boxes = []
        self.standing_duration = {}
        self.running = False
        self.thread = None
        
        self.frame_count = 0
        self.processing_start_time = time.time()
        self.last_detection_time = time.time()
        
        self.abnormal_threshold = 10 
        self.proximity_threshold = 100
        self.crowd_density_threshold = 0.3
        
        self._cleanup_timer = 0
        
    def start(self) -> bool:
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
            self.thread.join(timeout=3)
        
        self.heatmap = None
        self.prev_boxes.clear()
        self.standing_duration.clear()
        
        logger.info(f"Stopped processing camera {self.camera_info.cam_id}")
        
    def get_processing_fps(self) -> float:
        elapsed = time.time() - self.processing_start_time
        return self.frame_count / elapsed if elapsed > 0 else 0.0
        
    def _process_frames(self):
        consecutive_failures = 0
        max_consecutive_failures = 20
        
        while self.running:
            try:
                frame = self.rtsp_capture.get_frame(timeout=5.0)
                
                if frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        logger.error(f"Too many consecutive frame failures for camera {self.camera_info.cam_id}, attempting restart")
                        self._restart_capture()
                        consecutive_failures = 0
                    time.sleep(0.5)
                    continue
                    
                consecutive_failures = 0
                self.frame_count += 1
                
                if not self.rtsp_capture.is_healthy():
                    logger.warning(f"Camera {self.camera_info.cam_id} is not healthy, skipping processing")
                    time.sleep(1)
                    continue
                
                if self.frame_count % CONFIG['processing_interval'] != 0:
                    continue
                
                if not self._validate_frame(frame):
                    logger.warning(f"Invalid frame from camera {self.camera_info.cam_id}")
                    continue
                
                try:
                    frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                except Exception as e:
                    logger.error(f"Error resizing frame for camera {self.camera_info.cam_id}: {e}")
                    continue
                
                self._process_single_frame(frame)
                
            except Exception as e:
                logger.error(f"Error processing frame for camera {self.camera_info.cam_id}: {e}")
                consecutive_failures += 1
                time.sleep(1)
    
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
    
    def _restart_capture(self):
        logger.info(f"Restarting capture for camera {self.camera_info.cam_id}")
        
        try:
            self.rtsp_capture.stop()
            time.sleep(2)
            
            self.rtsp_capture = RTSPCapture(self.camera_info.rtsp)
            success = self.rtsp_capture.start()
            
            if success:
                logger.info(f"Successfully restarted capture for camera {self.camera_info.cam_id}")
            else:
                logger.error(f"Failed to restart capture for camera {self.camera_info.cam_id}")
        except Exception as e:
            logger.error(f"Error restarting capture for camera {self.camera_info.cam_id}: {e}")
    
    def _process_single_frame(self, frame):
        try:
            is_crowded, fg_mask, crowd_density = self._analyze_crowd_behavior(frame)
            self.heatmap = self._update_heatmap_with_decay(self.heatmap, fg_mask)
            
            try:
                results = model(frame, verbose=False, conf=CONFIG['detection_confidence_threshold'])
            except Exception as e:
                logger.error(f"YOLO detection failed for camera {self.camera_info.cam_id}: {e}")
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
                        
                        activity_duration = 0
                        if class_label == 'standing':
                            if box_id not in self.standing_duration:
                                self.standing_duration[box_id] = current_time
                            activity_duration = current_time - self.standing_duration[box_id]
                        else:
                            self.standing_duration.pop(box_id, None)
                        
                        current_boxes.append((x1, y1, x2, y2, class_label, confidence))
                        detected_activities.append(class_label)
                        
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
            
            try:
                heatmap_b64 = self._generate_heatmap_base64()
                status = "abnormal" if abnormal_activities else "normal"
                primary_activity = abnormal_activities[0] if abnormal_activities else (
                    detected_activities[0] if detected_activities else "none"
                )
                threshold = ACTIVITY_THRESHOLDS.get(primary_activity, {}).get("threshold", 0.3)
                
                detection_results[self.camera_info.cam_id] = DetectionResult(
                    camera_id=self.camera_info.cam_id,
                    status=status,
                    crowd_density=round(crowd_density, 3),
                    activity_type=primary_activity,
                    threshold=round(threshold, 3),
                    heatmap=heatmap_b64
                )
                
                self.last_detection_time = current_time
                
                self._cleanup_timer += 1
                if self._cleanup_timer % 100 == 0:
                    self._cleanup_old_tracking_data(current_time)
                    
            except Exception as e:
                logger.error(f"Error generating detection results for camera {self.camera_info.cam_id}: {e}")
                
        except Exception as e:
            logger.error(f"Error in _process_single_frame for camera {self.camera_info.cam_id}: {e}")
    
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
            logger.error(f"Error generating heatmap base64 for camera {self.camera_info.cam_id}: {e}")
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

    def _cleanup_old_tracking_data(self, current_time: float):
        cutoff_time = current_time - 30
        self.standing_duration = {
            k: v for k, v in self.standing_duration.items() 
            if v > cutoff_time
        }
    
    def get_health_status(self) -> dict:
        return {
            "camera_id": self.camera_info.cam_id,
            "rtsp_url": self.camera_info.rtsp,
            "is_running": self.running,
            "rtsp_healthy": self.rtsp_capture.is_healthy() if self.rtsp_capture else False,
            "frame_count": self.frame_count,
            "last_detection": self.last_detection_time,
            "processing_fps": self.get_processing_fps(),
            "rtsp_fps": self.rtsp_capture.get_fps() if self.rtsp_capture else 0,
            "standing_objects": len(self.standing_duration)
        }

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Anomatrix API...")
    
    cameras = await fetch_cameras_from_backend()
    if cameras:
        update_cameras(cameras)
    
    refresh_task = asyncio.create_task(camera_refresh_task())
    
    logger.info("API started successfully")
    
    yield
    
    logger.info("Shutting down...")
    refresh_task.cancel()
    
    for processor in camera_processors.values():
        processor.stop()
    
    gc.collect()
    logger.info("Shutdown complete")

app = FastAPI(
    title="Anomatrix Enhanced", 
    version="2.1.0",
    description="Enhanced Multi-Camera Anomaly Detection System",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

def update_cameras(new_cameras: List[CameraInfo]):
    global cameras_data, camera_processors
    
    new_camera_ids = {cam.cam_id for cam in new_cameras}
    current_camera_ids = set(cameras_data.keys())
    
    removed_cameras = current_camera_ids - new_camera_ids
    for cam_id in removed_cameras:
        if cam_id in camera_processors:
            camera_processors[cam_id].stop()
            del camera_processors[cam_id]
        cameras_data.pop(cam_id, None)
        detection_results.pop(cam_id, None)
        logger.info(f"Removed camera {cam_id}")
    
    for camera in new_cameras:
        if camera.cam_id not in current_camera_ids:
            cameras_data[camera.cam_id] = camera
            processor = CameraProcessor(camera)
            if processor.start():
                camera_processors[camera.cam_id] = processor
                logger.info(f"Added camera {camera.cam_id}")
            else:
                logger.error(f"Failed to start camera {camera.cam_id}")
        else:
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
            await asyncio.sleep(CONFIG['camera_refresh_interval'])
        except asyncio.CancelledError:
            logger.info("Camera refresh task cancelled")
            break
        except Exception as e:
            logger.error(f"Error in camera refresh task: {e}")
            await asyncio.sleep(CONFIG['camera_refresh_interval'])

@app.get("/")
async def root():
    return {
        "message": "Anomatrix", 
        "version": "2.1.0",
        "description": "Multi-Camera Anomaly Detection System"
    }

@app.get("/health")
async def health_check():
    import psutil
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    uptime = time.time() - start_time
    
    fps_values = []
    for processor in camera_processors.values():
        fps = processor.get_processing_fps()
        if fps > 0:
            fps_values.append(fps)
    
    avg_fps = sum(fps_values) / len(fps_values) if fps_values else 0.0
    
    return SystemStats(
        active_cameras=len(camera_processors),
        total_detections=len(detection_results),
        system_memory_mb=round(memory_mb, 2),
        uptime_seconds=round(uptime, 2),
        average_fps=round(avg_fps, 2)
    )

@app.get("/cameras")
async def get_cameras():
    return list(cameras_data.values())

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
            update_cameras(cameras)
            return {
                "status": "success",
                "message": "Cameras refreshed successfully", 
                "camera_count": len(cameras)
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

@app.get("/stats/{camera_id}")
async def get_camera_stats(camera_id: int):
    if camera_id not in camera_processors:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    processor = camera_processors[camera_id]
    
    return {
        "camera_id": camera_id,
        "processing_fps": round(processor.get_processing_fps(), 2),
        "frame_count": processor.frame_count,
        "rtsp_fps": round(processor.rtsp_capture.get_fps(), 2),
        "last_detection": processor.last_detection_time,
        "standing_objects": len(processor.standing_duration)
    }

@app.get("/camera-health/{camera_id}")
async def get_camera_health(camera_id: int):
    if camera_id not in camera_processors:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    return camera_processors[camera_id].get_health_status()

@app.get("/camera-health")
async def get_all_cameras_health():
    health_status = {}
    for camera_id, processor in camera_processors.items():
        health_status[camera_id] = processor.get_health_status()
    return health_status

@app.get("/config")
async def get_configuration():
    return {
        "config": CONFIG,
        "activity_thresholds": ACTIVITY_THRESHOLDS,
        "model_classes": len(class_names) if class_names else 0
    }

@app.post("/restart-camera/{camera_id}")
async def restart_camera(camera_id: int):
    if camera_id not in camera_processors:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    try:
        processor = camera_processors[camera_id]
        processor._restart_capture()
        return {
            "status": "success",
            "message": f"Camera {camera_id} restart initiated"
        }
    except Exception as e:
        logger.error(f"Error restarting camera {camera_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to restart camera {camera_id}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info",
        access_log=True
    )