from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import asyncio
import cv2
import numpy as np
from collections import deque, defaultdict
import time
from datetime import datetime
import threading
import queue
import base64
from ultralytics import YOLO
import uuid
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Anomatrix")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class CameraRequest(BaseModel):
    rtsp_url: str
    camera_id: Optional[str] = None
    fps_limit: Optional[int] = 10

class CameraResponse(BaseModel):
    camera_id: str
    status: str
    message: str

class DetectionResult(BaseModel):
    camera_id: str
    timestamp: str
    status: str  # NORMAL or ABNORMAL
    detections: List[Dict[str, Any]]
    crowd_density: float
    frame: Optional[str] = None

class CameraInfo(BaseModel):
    camera_id: str
    rtsp_url: str
    status: str
    fps: int
    resolution: tuple
    start_time: str

active_streams: Dict[str, 'CameraStream'] = {}

model = YOLO("../models/best_yolov8x.pt", task="detect")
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
    "walking_with_weapon": {"normal": (0, 255, 128), "abnormal": (0, 0, 255)}
}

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

class CameraStream:
    def __init__(self, camera_id: str, rtsp_url: str, fps_limit: int = 10):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.fps_limit = fps_limit
        self.is_running = False
        self.cap = None
        self.thread = None
        self.latest_result = None
        self.websocket_clients = []
        self.result_queue = queue.Queue(maxsize=10)
        
        self.motion_threshold = 2000
        self.crowd_density_threshold = 0.3
        self.proximity_threshold = 100
        self.abnormal_threshold = 10
        self.gathering_threshold = 3
        
        self.motion_history = deque(maxlen=30)
        self.standing_duration = {}
        self.prev_boxes = []
        self.trajectories = defaultdict(list)
        self.heatmap = None
        
        self.backSub = cv2.createBackgroundSubtractorMOG2(
            history=500, 
            varThreshold=16, 
            detectShadows=True
        )
        
        self.start_time = datetime.now()
        self.frame_count = 0
        self.fps = 0
        self.resolution = (1280, 720)
        
    def start(self):
        """Start the camera stream processing"""
        if not self.is_running:
            self.is_running = True
            self.thread = threading.Thread(target=self._process_stream)
            self.thread.daemon = True
            self.thread.start()
            logger.info(f"Started stream for camera {self.camera_id}")
            
    def stop(self):
        """Stop the camera stream processing"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5)
        if self.cap:
            self.cap.release()
        logger.info(f"Stopped stream for camera {self.camera_id}")
        
    def _process_stream(self):
        """Main processing loop for the camera stream"""
        try:
            self.cap = cv2.VideoCapture(self.rtsp_url)
            if not self.cap.isOpened():
                logger.error(f"Failed to open stream: {self.rtsp_url}")
                return
                
            self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            frame_skip = max(1, self.fps // self.fps_limit)
            
            frame_count = 0
            prev_gray = None
            
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning(f"Failed to read frame from camera {self.camera_id}")
                    time.sleep(0.1)
                    continue
                    
                frame_count += 1
                
                # Skip frames to achieve target FPS
                if frame_count % frame_skip != 0:
                    continue
                    
                # Resize frame
                frame = cv2.resize(frame, self.resolution)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Process frame
                result = self._process_frame(frame, gray, prev_gray)
                prev_gray = gray
                
                # Store result
                self.latest_result = result
                
                # Add to queue for websocket clients
                if not self.result_queue.full():
                    self.result_queue.put(result)
                    
                self.frame_count += 1
                
        except Exception as e:
            logger.error(f"Error in camera stream {self.camera_id}: {str(e)}")
        finally:
            if self.cap:
                self.cap.release()
                
    def _process_frame(self, frame, gray, prev_gray):
        """Process a single frame and return detection results"""
        current_time = time.time()
        
        # Analyze crowd behavior
        is_crowded, fg_mask, crowd_density = self._analyze_crowd_behavior(frame)
        
        # Update heatmap
        if self.heatmap is None:
            self.heatmap = np.zeros(fg_mask.shape, dtype=np.float32)
        self.heatmap += fg_mask.astype(np.float32)
        
        results = model(frame)
        current_boxes = []
        detections = []
        abnormal_activities = []
        
        sudden_movement = self._detect_sudden_movement(self.prev_boxes, current_boxes)
        
        for r in results:
            boxes = r.boxes
            
            for box in boxes:
                cls_id = int(box.cls)
                class_label = class_names[cls_id]
                confidence = float(box.conf)
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                box_id = f"{box_center[0]}_{box_center[1]}"
                
                is_abnormal = self._is_activity_abnormal(
                    class_label, crowd_density, sudden_movement
                )
                
                if is_abnormal:
                    abnormal_activities.append(class_label)
                    
                current_boxes.append((x1, y1, x2, y2, class_label))
                
                # Add detection to results
                detections.append({
                    "class": class_label,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                    "is_abnormal": is_abnormal,
                    "center": list(box_center)
                })
                
                color = colors.get(class_label, {}).get(
                    "abnormal" if is_abnormal else "normal", 
                    (0, 255, 0)
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_label} {'ABNORMAL' if is_abnormal else 'NORMAL'}"
                cv2.putText(
                    frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
                
        self.prev_boxes = current_boxes.copy()
        
        overall_status = "ABNORMAL" if abnormal_activities else "NORMAL"
        
        cv2.putText(
            frame, f"Status: {overall_status}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 0, 255) if overall_status == "ABNORMAL" else (0, 255, 0), 2
        )
        cv2.putText(
            frame, f"Density: {crowd_density:.2f}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return DetectionResult(
            camera_id=self.camera_id,
            timestamp=datetime.now().isoformat(),
            status=overall_status,
            detections=detections,
            crowd_density=float(crowd_density),
            frame=frame_base64
        )
        
    def _analyze_crowd_behavior(self, frame):
        """Analyze crowd behavior using background subtraction"""
        fg_mask = self.backSub.apply(frame)
        
        # Remove noise
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        motion_pixels = cv2.countNonZero(fg_mask)
        total_pixels = frame.shape[0] * frame.shape[1]
        crowd_density = motion_pixels / total_pixels
        
        is_crowd = crowd_density > self.crowd_density_threshold
        
        return is_crowd, fg_mask, crowd_density
        
    def _is_activity_abnormal(self, activity, crowd_density, sudden_movement):
        """Determine if an activity is abnormal"""
        always_abnormal = {"fighting", "robbery", "armed", "lying_down"}
        if activity in always_abnormal:
            return True
            
        if activity in {"standing", "walking"}:
            return sudden_movement
            
        threshold = activity_thresholds.get(activity, 0.3)
        return crowd_density > threshold
        
    def _detect_sudden_movement(self, prev_boxes, current_boxes):
        """Detect sudden movement between frames"""
        if not prev_boxes or not current_boxes:
            return False
            
        for prev_box in prev_boxes[:min(len(prev_boxes), len(current_boxes))]:
            prev_center = ((prev_box[0] + prev_box[2]) // 2, 
                          (prev_box[1] + prev_box[3]) // 2)
            
            min_distance = float('inf')
            for curr_box in current_boxes:
                curr_center = ((curr_box[0] + curr_box[2]) // 2,
                             (curr_box[1] + curr_box[3]) // 2)
                distance = np.sqrt((prev_center[0] - curr_center[0])**2 + 
                                 (prev_center[1] - curr_center[1])**2)
                min_distance = min(min_distance, distance)
                
            if min_distance > self.proximity_threshold:
                return True
                
        return False

# endpoints
@app.get("/")
async def root():
    return {"message": "Anomatrix", "version": "1.0"}

@app.post("/camera/start")
async def start_camera(request: CameraRequest):
    """Start processing a camera stream"""
    camera_id = request.camera_id or str(uuid.uuid4())
    
    if camera_id in active_streams:
        return CameraResponse(
            camera_id=camera_id,
            status="error",
            message="Camera already active"
        )
    
    try:
        stream = CameraStream(camera_id, request.rtsp_url, request.fps_limit or 30)
        stream.start()
        active_streams[camera_id] = stream
        
        return CameraResponse(
            camera_id=camera_id,
            status="success",
            message="Camera stream started successfully"
        )
    except Exception as e:
        return CameraResponse(
            camera_id=camera_id,
            status="error",
            message=str(e)
        )

@app.post("/camera/{camera_id}/stop")
async def stop_camera(camera_id: str):
    """Stop processing a camera stream"""
    if camera_id not in active_streams:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    stream = active_streams[camera_id]
    stream.stop()
    del active_streams[camera_id]
    
    return CameraResponse(
        camera_id=camera_id,
        status="success",
        message="Camera stream stopped"
    )

@app.get("/camera/{camera_id}/status")
async def get_camera_status(camera_id: str):
    """Get current status of a camera stream"""
    if camera_id not in active_streams:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    stream = active_streams[camera_id]
    
    return CameraInfo(
        camera_id=camera_id,
        rtsp_url=stream.rtsp_url,
        status="active" if stream.is_running else "inactive",
        fps=stream.fps,
        resolution=stream.resolution,
        start_time=stream.start_time.isoformat()
    )

@app.get("/camera/{camera_id}/latest")
async def get_latest_detection(camera_id: str):
    """Get the latest detection result for a camera"""
    if camera_id not in active_streams:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    stream = active_streams[camera_id]
    
    if stream.latest_result is None:
        return JSONResponse(
            status_code=204,
            content={"message": "No detections available yet"}
        )
    
    return stream.latest_result

@app.get("/cameras")
async def list_cameras():
    """List all active camera streams"""
    cameras = []
    for camera_id, stream in active_streams.items():
        cameras.append({
            "camera_id": camera_id,
            "rtsp_url": stream.rtsp_url,
            "status": "active" if stream.is_running else "inactive",
            "fps": stream.fps,
            "frame_count": stream.frame_count
        })
    
    return {"cameras": cameras, "total": len(cameras)}

@app.websocket("/ws/{camera_id}")
async def websocket_endpoint(websocket: WebSocket, camera_id: str):
    """WebSocket endpoint for real-time detection results"""
    await websocket.accept()
    
    if camera_id not in active_streams:
        await websocket.send_json({
            "error": "Camera not found"
        })
        await websocket.close()
        return
    
    stream = active_streams[camera_id]
    stream.websocket_clients.append(websocket)
    
    try:
        while True:
            # Send latest result if available
            if stream.latest_result:
                result_dict = stream.latest_result.dict()
                await websocket.send_json(result_dict)
            
            await asyncio.sleep(0.1)  # 10 FPS max for websocket updates
            
    except WebSocketDisconnect:
        stream.websocket_clients.remove(websocket)
        logger.info(f"WebSocket disconnected for camera {camera_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
        if websocket in stream.websocket_clients:
            stream.websocket_clients.remove(websocket)

@app.get("/camera/{camera_id}/stream")
async def stream_video(camera_id: str):
    """Stream processed video frames"""
    if camera_id not in active_streams:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    stream = active_streams[camera_id]
    
    async def generate():
        while True:
            if stream.latest_result and stream.latest_result.frame:
                frame_data = base64.b64decode(stream.latest_result.frame)
                yield (b'--frame\r\n'
                      b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')
            await asyncio.sleep(0.1)
    
    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up all camera streams on shutdown"""
    for camera_id, stream in active_streams.items():
        stream.stop()
    active_streams.clear()
    logger.info("All camera streams stopped")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)