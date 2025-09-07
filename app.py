from fastapi import FastAPI, HTTPException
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Anomatrix", version="1.0")

model = YOLO("models/best_yolov8x.pt", task="detect")
class_names = model.names

active_streams: Dict[str, 'CameraStream'] = {}

class CameraRequest(BaseModel):
    cam_id: str
    rtsp_url: str


class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    is_abnormal: bool


class StreamResponse(BaseModel):
    timestamp: str
    status: str
    detections: List[DetectionResult]
    crowd_density: float


class CameraStream:
    def __init__(self, cam_id: str, rtsp_url: str):
        self.cam_id = cam_id
        self.rtsp_url = rtsp_url
        self.cap = None
        self.is_running = False
        self.latest_result = None
        self.thread = None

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
            self.cap = cv2.VideoCapture(self.rtsp_url)
            if not self.cap.isOpened():
                raise Exception(f"Failed to open camera stream: {self.rtsp_url}")

            self.is_running = True
            self.thread = threading.Thread(target=self._process_stream, daemon=True)
            self.thread.start()
            logger.info(f"Started stream for camera {self.cam_id}")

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

        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning(f"Failed to read frame from camera {self.cam_id}")
                    continue

                count += 1
                if count % 3 != 0:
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
                    crowd_density=round(crowd_density, 2)
                )

                time.sleep(0.1)

            except Exception as e:
                logger.error(f"Error processing frame for camera {self.cam_id}: {str(e)}")
                continue

    def get_latest_result(self) -> Optional[StreamResponse]:
        return self.latest_result


@app.post("/start_stream")
async def start_camera_stream(request: CameraRequest):
    try:
        if request.cam_id in active_streams:
            raise HTTPException(status_code=400, detail=f"Stream {request.cam_id} already active")

        stream = CameraStream(request.cam_id, request.rtsp_url)
        stream.start_stream()

        active_streams[request.cam_id] = stream

        return {"message": f"Stream {request.cam_id} started successfully"}

    except Exception as e:
        logger.error(f"Error starting stream {request.cam_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/stop_stream/{cam_id}")
async def stop_camera_stream(cam_id: str):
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
async def get_stream_status(cam_id: str) -> StreamResponse:
    try:
        if cam_id not in active_streams:
            raise HTTPException(status_code=404, detail=f"Stream {cam_id} not found")

        stream = active_streams[cam_id]
        result = stream.get_latest_result()

        if result is None:
            # Return default response if no detection yet
            return StreamResponse(
                timestamp=datetime.now().isoformat(),
                status="NORMAL",
                detections=[],
                crowd_density=0.0
            )

        return result

    except Exception as e:
        logger.error(f"Error getting status for stream {cam_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/active_streams")
async def list_active_streams():
    return {
        "active_streams": list(active_streams.keys()),
        "total_count": len(active_streams)
    }


@app.get("/stream_results/{cam_id}")
async def stream_results(cam_id: str):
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

            await asyncio.sleep(1)  # Check every second

    return StreamingResponse(
        generate_results(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down API, stopping all streams...")
    for cam_id in list(active_streams.keys()):
        active_streams[cam_id].stop_stream()
    active_streams.clear()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)