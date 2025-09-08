from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Dict, List, Optional
import uvicorn
import asyncio
import cv2
import numpy as np
from collections import deque
import time
import datetime
from datetime import datetime
import threading
from ultralytics import YOLO
import logging
import aiohttp
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Anomatrix", version="2.0")

try:
    model = YOLO("models/best_yolov8x.pt", task="detect")
    class_names = model.names
    logger.info("YOLO model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {e}")
    model = None
    class_names = {}

active_streams: Dict[int, 'CameraStream'] = {}
backend_api_url = "http://drifters.runasp.net/index.html"
camera_sync_interval = 30
camera_sync_task = None
uploaded_videos_dir = Path("uploaded_videos")
uploaded_videos_dir.mkdir(exist_ok=True)

class BackendCamera(BaseModel):
    id: int
    rtsp_url: Optional[str] = None
    name: Optional[str] = None
    location: Optional[str] = None
    active: bool = True

class CameraRequest(BaseModel):
    cam_id: int
    rtsp_url: Optional[str] = None
    video_path: Optional[str] = None

class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    is_abnormal: bool

class StreamResponse(BaseModel):
    timestamp: str
    status: str
    detections: List[DetectionResult]
    crowd_density: float
    camera_id: int
    source_type: str  # "rtsp" or "video"

class APIConfig(BaseModel):
    backend_api_url: str
    sync_interval: int = 30

class CameraStream:
    def __init__(self, cam_id: int, rtsp_url: Optional[str] = None, video_path: Optional[str] = None):
        self.cam_id = cam_id
        self.rtsp_url = rtsp_url
        self.video_path = video_path
        self.cap = None
        self.is_running = False
        self.latest_result = None
        self.thread = None
        self.source_type = "rtsp" if rtsp_url else "video"
        self.video_loop = True
        
        self.motion_history = deque(maxlen=30)
        self.standing_duration = {}
        self.abnormal_threshold = 10
        self.gathering_threshold = 3
        self.proximity_threshold = 100
        self.motion_threshold = 2000
        self.crowd_density_threshold = 0.3

        self.activity_thresholds = {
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

        self.backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        self.prev_boxes = []
        self.prev_gray = None
        self.heatmap = None

    def start_stream(self):
        if self.is_running:
            return

        try:
            source = self.rtsp_url if self.rtsp_url else self.video_path
            if not source:
                raise Exception(f"No valid source provided for camera {self.cam_id}")

            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                raise Exception(f"Failed to open source: {source}")

            self.is_running = True
            self.thread = threading.Thread(target=self._process_stream, daemon=True)
            self.thread.start()
            logger.info(f"Started stream for camera {self.cam_id} from {self.source_type}")

        except Exception as e:
            logger.error(f"Error starting stream for camera {self.cam_id}: {str(e)}")
            raise

    def stop_stream(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        logger.info(f"Stopped stream for camera {self.cam_id}")

    def calculate_distance(self, point1, point2):
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def analyze_crowd_behavior(self, frame):
        fgMask = self.backSub.apply(frame)

        kernel = np.ones((5, 5), np.uint8)
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel)

        motion_pixels = cv2.countNonZero(fgMask)
        total_pixels = frame.shape[0] * frame.shape[1]
        crowd_density = motion_pixels / total_pixels

        is_crowd = crowd_density > self.crowd_density_threshold
        return is_crowd, fgMask, crowd_density

    def is_activity_abnormal(self, activity, crowd_density, sudden_movement):
        always_abnormal_activities = {"fighting", "robbery", "armed", "lying_down"}
        if activity in always_abnormal_activities:
            return True

        if activity in {"standing", "walking"}:
            return sudden_movement

        threshold = self.activity_thresholds.get(activity, 0.3)
        return crowd_density > threshold

    def detect_sudden_movement(self, prev_boxes, current_boxes):
        if len(prev_boxes) == 0 or len(current_boxes) == 0:
            return False

        for prev_box, curr_box in zip(prev_boxes, current_boxes):
            prev_center = ((prev_box[0] + prev_box[2]) // 2, (prev_box[1] + prev_box[3]) // 2)
            curr_center = ((curr_box[0] + curr_box[2]) // 2, (curr_box[1] + curr_box[3]) // 2)

            distance = self.calculate_distance(prev_center, curr_center)
            if distance > self.proximity_threshold:
                return True
        return False

    def _process_stream(self):
        count = 0
        frame_count = 0

        while self.is_running:
            try:
                ret, frame = self.cap.read()
                
                # Handle video file looping
                if not ret and self.source_type == "video" and self.video_loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                
                if not ret:
                    if self.source_type == "rtsp":
                        logger.warning(f"Failed to read frame from RTSP camera {self.cam_id}")
                        # Try to reconnect
                        self.cap.release()
                        time.sleep(1)
                        self.cap = cv2.VideoCapture(self.rtsp_url)
                        continue
                    else:
                        logger.info(f"Video ended for camera {self.cam_id}")
                        break

                count += 1
                if count % 3 != 0:
                    continue

                if model is None:
                    logger.warning("YOLO model not loaded, skipping detection")
                    time.sleep(0.1)
                    continue

                frame = cv2.resize(frame, (1280, 720))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                is_crowded, fg_mask, crowd_density = self.analyze_crowd_behavior(frame)

                results = model(frame)
                current_boxes = []
                detections = []
                abnormal_activities = []

                sudden_movement = self.detect_sudden_movement(self.prev_boxes, current_boxes)

                for r in results:
                    boxes = r.boxes

                    for box in boxes:
                        cls_id = int(box.cls)
                        class_label = class_names[cls_id]
                        confidence = float(box.conf)

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        current_boxes.append((x1, y1, x2, y2, class_label))

                        is_abnormal = self.is_activity_abnormal(class_label, crowd_density, sudden_movement)

                        detection = DetectionResult(
                            class_name=class_label,
                            confidence=confidence,
                            is_abnormal=is_abnormal
                        )
                        detections.append(detection)

                        if is_abnormal:
                            abnormal_activities.append(class_label)

                self.prev_boxes = current_boxes.copy()
                self.prev_gray = gray

                # Create response
                overall_status = "ABNORMAL" if abnormal_activities else "NORMAL"

                self.latest_result = StreamResponse(
                    timestamp=datetime.now().isoformat(),
                    status=overall_status,
                    detections=detections,
                    crowd_density=round(crowd_density, 2),
                    camera_id=self.cam_id,
                    source_type=self.source_type
                )

                time.sleep(0.1)

            except Exception as e:
                logger.error(f"Error processing frame for camera {self.cam_id}: {str(e)}")
                continue

    def get_latest_result(self) -> Optional[StreamResponse]:
        return self.latest_result

async def fetch_cameras_from_backend():
    """Fetch camera list from backend API"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{backend_api_url}/api/cameras") as response:
                if response.status == 200:
                    data = await response.json()
                    cameras = [BackendCamera(**camera) for camera in data.get('cameras', [])]
                    logger.info(f"Fetched {len(cameras)} cameras from backend")
                    return cameras
                else:
                    logger.error(f"Failed to fetch cameras: HTTP {response.status}")
                    return []
    except Exception as e:
        logger.error(f"Error fetching cameras from backend: {str(e)}")
        return []

async def sync_cameras_with_backend():
    """Synchronize cameras with backend API"""
    try:
        backend_cameras = await fetch_cameras_from_backend()
        backend_cam_ids = {cam.id for cam in backend_cameras if cam.active}
        current_cam_ids = set(active_streams.keys())

        cameras_to_stop = current_cam_ids - backend_cam_ids
        for cam_id in cameras_to_stop:
            logger.info(f"Stopping camera {cam_id} - not found in backend or inactive")
            active_streams[cam_id].stop_stream()
            del active_streams[cam_id]

        # start new cameras
        for camera in backend_cameras:
            cam_id = camera.id
            if camera.active and cam_id not in active_streams and camera.rtsp_url:
                try:
                    logger.info(f"Starting new camera {cam_id} from backend")
                    stream = CameraStream(cam_id, camera.rtsp_url)
                    stream.start_stream()
                    active_streams[cam_id] = stream
                except Exception as e:
                    logger.error(f"Failed to start camera {cam_id}: {str(e)}")

        logger.info(f"Camera sync completed. Active streams: {len(active_streams)}")

    except Exception as e:
        logger.error(f"Error during camera synchronization: {str(e)}")

async def periodic_camera_sync():
    while True:
        try:
            await sync_cameras_with_backend()
            await asyncio.sleep(camera_sync_interval)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Error in periodic camera sync: {str(e)}")
            await asyncio.sleep(10) 

@app.post("/configure")
async def configure_api(config: APIConfig):
    """Configure backend API URL and sync interval"""
    global backend_api_url, camera_sync_interval
    backend_api_url = config.backend_api_url
    camera_sync_interval = config.sync_interval
    return {"message": "Configuration updated successfully"}

@app.post("/sync_cameras")
async def manual_camera_sync():
    """Manually trigger camera synchronization"""
    await sync_cameras_with_backend()
    return {
        "message": "Camera synchronization completed",
        "active_cameras": len(active_streams),
        "camera_ids": list(active_streams.keys())
    }

@app.post("/upload_video/{cam_id}")
async def upload_video(cam_id: int, file: UploadFile = File(...)):
    try:
        # Stop existing stream if running
        if cam_id in active_streams:
            active_streams[cam_id].stop_stream()
            del active_streams[cam_id]

        file_extension = Path(file.filename).suffix
        video_path = uploaded_videos_dir / f"{cam_id}_{int(time.time())}{file_extension}"
        
        with open(video_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        stream = CameraStream(cam_id, video_path=str(video_path))
        stream.start_stream()
        active_streams[cam_id] = stream

        return {
            "message": f"Video uploaded and stream started for camera {cam_id}",
            "video_path": str(video_path)
        }

    except Exception as e:
        logger.error(f"Error uploading video for camera {cam_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/start_stream")
async def start_camera_stream(request: CameraRequest):
    """Manually start a camera stream"""
    try:
        if request.cam_id in active_streams:
            raise HTTPException(status_code=400, detail=f"Stream {request.cam_id} already active")

        if not request.rtsp_url and not request.video_path:
            raise HTTPException(status_code=400, detail="Either rtsp_url or video_path must be provided")

        stream = CameraStream(request.cam_id, request.rtsp_url, request.video_path)
        stream.start_stream()
        active_streams[request.cam_id] = stream

        return {"message": f"Stream {request.cam_id} started successfully"}

    except Exception as e:
        logger.error(f"Error starting stream {request.cam_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/stop_stream/{cam_id}")
async def stop_camera_stream(cam_id: int):
    try:
        if cam_id not in active_streams:
            raise HTTPException(status_code=404, detail=f"Stream {cam_id} not found")

        active_streams[cam_id].stop_stream()
        del active_streams[cam_id]

        return {"message": f"Stream {cam_id} stopped successfully"}

    except Exception as e:
        logger.error(f"Error stopping stream {cam_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stream_status/{cam_id}")
async def get_stream_status(cam_id: int) -> StreamResponse:
    """Get current status for a specific camera"""
    try:
        if cam_id not in active_streams:
            raise HTTPException(status_code=404, detail=f"Stream {cam_id} not found")

        stream = active_streams[cam_id]
        result = stream.get_latest_result()

        if result is None:
            return StreamResponse(
                timestamp=datetime.now().isoformat(),
                status="NORMAL",
                detections=[],
                crowd_density=0.0,
                camera_id=cam_id,
                source_type=stream.source_type
            )

        return result

    except Exception as e:
        logger.error(f"Error getting status for stream {cam_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/active_streams")
async def list_active_streams():
    """List all active camera streams"""
    stream_info = []
    for cam_id, stream in active_streams.items():
        stream_info.append({
            "cam_id": cam_id,
            "source_type": stream.source_type,
            "is_running": stream.is_running
        })
    
    return {
        "active_streams": stream_info,
        "total_count": len(active_streams)
    }

@app.get("/all_results")
async def get_all_results():
    results = {}
    for cam_id, stream in active_streams.items():
        result = stream.get_latest_result()
        if result:
            results[cam_id] = result
        else:
            results[cam_id] = StreamResponse(
                timestamp=datetime.now().isoformat(),
                status="NORMAL",
                detections=[],
                crowd_density=0.0,
                camera_id=cam_id,
                source_type=stream.source_type
            )
    
    return results

@app.get("/stream_results/{cam_id}")
async def stream_results(cam_id: int):
    if cam_id not in active_streams:
        raise HTTPException(status_code=404, detail=f"Stream {cam_id} not found")

    async def generate_results():
        stream = active_streams[cam_id]
        last_result = None

        while cam_id in active_streams:
            current_result = stream.get_latest_result()

            if current_result != last_result:
                if current_result:
                    yield f"data: {current_result.json()}\n\n"
                last_result = current_result

            await asyncio.sleep(1)

    return StreamingResponse(
        generate_results(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )

@app.get("/stream_all_results")
async def stream_all_results():
    async def generate_all_results():
        last_results = {}

        while True:
            current_results = {}
            
            for cam_id, stream in active_streams.items():
                result = stream.get_latest_result()
                if result:
                    current_results[cam_id] = result

            if current_results != last_results:
                yield f"data: {json.dumps({k: v.dict() for k, v in current_results.items()})}\n\n"
                last_results = current_results.copy()

            await asyncio.sleep(1)

    return StreamingResponse(
        generate_all_results(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )

@app.on_event("startup")
async def startup_event():
    global camera_sync_task
    logger.info("Starting Anomatrix API...")
    
    camera_sync_task = asyncio.create_task(periodic_camera_sync())
    
    await sync_cameras_with_backend()

@app.on_event("shutdown")
async def shutdown_event():
    global camera_sync_task
    
    logger.info("Shutting down API, stopping all streams...")
    
    if camera_sync_task:
        camera_sync_task.cancel()
        try:
            await camera_sync_task
        except asyncio.CancelledError:
            pass

    for cam_id in list(active_streams.keys()):
        active_streams[cam_id].stop_stream()
    active_streams.clear()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)