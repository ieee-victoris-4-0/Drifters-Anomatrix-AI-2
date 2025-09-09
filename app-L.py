import lightning as L
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from pydantic import BaseModel
from ultralytics import YOLO
import cv2
import numpy as np
import threading
import time
import os
import base64
import asyncio
import aiohttp
import aiofiles
from concurrent.futures import ThreadPoolExecutor
import uuid
from typing import Dict
import logging
import uvicorn


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FastAPIServe(L.LightningWork):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, parallel=True)
        self.fastapi_app = None

    def build_model(self):
        os.makedirs("models", exist_ok=True)
        model_path = "models/best_yolov8x.pt"
        
        return YOLO(model_path, task="detect")

    def run(self):
        cameras = {}
        results = {}
        camera_threads = {}
        results_lock = threading.Lock()
        cameras_lock = threading.Lock()

        FRAME_SKIP = 2
        HEATMAP_UPDATE_INTERVAL = 5
        BACKEND_POLL_INTERVAL = 5
        MAX_WORKERS = 2 

        os.makedirs("heatmaps", exist_ok=True)
        os.makedirs("temp_videos", exist_ok=True)

        BACKEND_API_URL = "http://drifters.runasp.net/api/Home/rtsp"

        executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

        model = self.build_model()

        class CameraResult(BaseModel):
            camera_id: int
            status: str
            crowd_density: float
            activity_type: str
            threshold: float
            heatmap: str

        class VideoResult(BaseModel):
            video_id: str
            status: str
            crowd_density: float
            activity_type: str
            threshold: float
            frame_count: int
            duration: float
            heatmap: str

        async def get_cameras_from_backend():
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
                    async with session.get(BACKEND_API_URL) as response:
                        if response.status == 200:
                            return await response.json()
                        else:
                            logger.error(f"Failed to fetch cameras: {response.status}")
                            return []
            except Exception as e:
                logger.error(f"Error fetching cameras: {e}")
                return []

        def process_frame_batch(frames, model, backSub):
            results = []
            for frame in frames:
                fgMask = backSub.apply(frame)
                motion_pixels = cv2.countNonZero(fgMask)
                total_pixels = frame.shape[0] * frame.shape[1]
                crowd_density = round(motion_pixels / total_pixels, 3)
                
                detections = model(frame)
                activity_type = "normal"
                threshold = 0.5
                status = "Normal"
                
                for r in detections:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls)
                            activity = model.names[cls_id]
                            
                            abnormal_activities = ["fighting", "robbery", "armed", "crawling_with_weapon", "walking_with_weapon"]
                            if activity in abnormal_activities:
                                activity_type = activity
                                threshold = float(box.conf)
                                status = "Abnormal"
                                break
                
                results.append({
                    'crowd_density': crowd_density,
                    'status': status,
                    'activity_type': activity_type,
                    'threshold': threshold,
                    'fgMask': fgMask
                })
            
            return results

        def process_camera_optimized(camera_id, rtsp_url):
            cap = cv2.VideoCapture(rtsp_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            heatmap = None
            backSub = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
            frame_count = 0
            frame_batch = []
            
            logger.info(f"Started processing camera {camera_id}")
            
            while cameras.get(camera_id, {}).get('active', False):
                ret, frame = cap.read()
                if not ret:
                    logger.warning(f"Failed to read frame from camera {camera_id}")
                    time.sleep(0.1)
                    continue
                
                frame_count += 1
                
                if frame_count % FRAME_SKIP != 0:
                    continue
                    
                frame = cv2.resize(frame, (640, 480))
                frame_batch.append(frame)
                
                if len(frame_batch) >= 3 or frame_count % 30 == 0:
                    try:
                        batch_results = process_frame_batch(frame_batch, model, backSub)
                        if batch_results:
                            latest_result = batch_results[-1]
                            
                            if frame_count % HEATMAP_UPDATE_INTERVAL == 0:
                                if heatmap is None:
                                    heatmap = np.zeros(latest_result['fgMask'].shape, dtype=np.float32)
                                heatmap += latest_result['fgMask'].astype(np.float32)
                                
                                heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
                                heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)
                                _, buffer = cv2.imencode('.jpg', heatmap_colored, [cv2.IMWRITE_JPEG_QUALITY, 70])
                                heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
                            else:
                                heatmap_b64 = results.get(camera_id, {}).get('heatmap', '')
                            
                            with results_lock:
                                results[camera_id] = {
                                    "camera_id": camera_id,
                                    "status": latest_result['status'],
                                    "crowd_density": latest_result['crowd_density'],
                                    "activity_type": latest_result['activity_type'],
                                    "threshold": round(latest_result['threshold'], 3),
                                    "heatmap": heatmap_b64
                                }
                        
                        frame_batch = []
                        
                    except Exception as e:
                        logger.error(f"Error processing camera {camera_id}: {e}")
                        frame_batch = []
                
                time.sleep(0.033)
            
            cap.release()
            logger.info(f"Stopped processing camera {camera_id}")

        async def update_cameras_from_backend():
            camera_data = await get_cameras_from_backend()
            
            if not camera_data:
                return
            
            current_cameras = []
            for cam in camera_data:
                camera_id = cam.get('id')
                rtsp_url = cam.get('rtsp')
                
                if camera_id and rtsp_url:
                    current_cameras.append((camera_id, rtsp_url))
            
            with cameras_lock:
                current_ids = [cam_id for cam_id, _ in current_cameras]
                
                for cam_id in list(cameras.keys()):
                    if cam_id not in current_ids:
                        cameras[cam_id]['active'] = False
                        if cam_id in camera_threads:
                            camera_threads[cam_id].join(timeout=1)
                            del camera_threads[cam_id]
                        del cameras[cam_id]
                        with results_lock:
                            if cam_id in results:
                                del results[cam_id]
                        logger.info(f"Removed camera {cam_id}")
                
                for camera_id, rtsp_url in current_cameras:
                    if camera_id not in cameras:
                        cameras[camera_id] = {'rtsp_url': rtsp_url, 'active': True}
                        thread = threading.Thread(
                            target=process_camera_optimized, 
                            args=(camera_id, rtsp_url), 
                            daemon=True
                        )
                        thread.start()
                        camera_threads[camera_id] = thread
                        logger.info(f"Added camera {camera_id}")

        async def background_camera_updater():
            while True:
                try:
                    await update_cameras_from_backend()
                    await asyncio.sleep(BACKEND_POLL_INTERVAL)
                except Exception as e:
                    logger.error(f"Error in background updater: {e}")
                    await asyncio.sleep(BACKEND_POLL_INTERVAL)

        def process_video_file(video_path: str, video_id: str) -> Dict:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise ValueError("Could not open video file")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            heatmap = None
            backSub = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
            
            frame_skip = max(1, frame_count // 100)
            processed_frames = 0
            
            overall_status = "Normal"
            max_crowd_density = 0
            detected_activity = "normal"
            max_threshold = 0.5
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                
                if current_frame % frame_skip != 0:
                    continue
                    
                processed_frames += 1
                frame = cv2.resize(frame, (640, 480))
                
                fgMask = backSub.apply(frame)
                motion_pixels = cv2.countNonZero(fgMask)
                total_pixels = frame.shape[0] * frame.shape[1]
                crowd_density = motion_pixels / total_pixels
                
                if crowd_density > max_crowd_density:
                    max_crowd_density = crowd_density
                
                if heatmap is None:
                    heatmap = np.zeros(fgMask.shape, dtype=np.float32)
                heatmap += fgMask.astype(np.float32)
                
                detections = model(frame)
                
                for r in detections:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls)
                            activity = model.names[cls_id]
                            confidence = float(box.conf)
                            
                            abnormal_activities = ["fighting", "robbery", "armed", "crawling_with_weapon", "walking_with_weapon"]
                            if activity in abnormal_activities and confidence > max_threshold:
                                detected_activity = activity
                                max_threshold = confidence
                                overall_status = "Abnormal"
            
            cap.release()
            
            heatmap_b64 = ""
            if heatmap is not None:
                heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
                heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)
                _, buffer = cv2.imencode('.jpg', heatmap_colored, [cv2.IMWRITE_JPEG_QUALITY, 70])
                heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
            
            return {
                "video_id": video_id,
                "status": overall_status,
                "crowd_density": round(max_crowd_density, 3),
                "activity_type": detected_activity,
                "threshold": round(max_threshold, 3),
                "frame_count": frame_count,
                "duration": round(duration, 2),
                "heatmap": heatmap_b64
            }

        async def cleanup_temp_file(file_path: str):
            try:
                await asyncio.sleep(60)
                if os.path.exists(file_path):
                    os.remove(file_path)
                    logger.info(f"Cleaned up temporary file: {file_path}")
            except Exception as e:
                logger.error(f"Error cleaning up file {file_path}: {e}")


        fastapi_app = FastAPI(title="Anomatrix API", version="1.0.0")

        @fastapi_app.on_event("startup")
        async def startup_event():
            await update_cameras_from_backend()
            asyncio.create_task(background_camera_updater())
            logger.info("Started automatic camera fetching from backend")

        @fastapi_app.get("/")
        def root():
            return {"message": "Anomatrix"}

        @fastapi_app.get("/results")
        def get_all_results():
            with results_lock:
                return list(results.values())

        @fastapi_app.get("/results/{camera_id}")
        def get_camera_result(camera_id: int):
            with results_lock:
                if camera_id not in results:
                    raise HTTPException(status_code=404, detail="Camera not found")
                return results[camera_id]

        @fastapi_app.get("/cameras")
        def get_active_cameras():
            with cameras_lock:
                return {
                    "active_cameras": list(cameras.keys()),
                    "count": len(cameras)
                }

        @fastapi_app.post("/refresh_cameras")
        async def refresh_cameras():
            await update_cameras_from_backend()
            with cameras_lock:
                return {"message": f"Refreshed cameras. Now processing {len(cameras)} cameras"}

        @fastapi_app.post("/upload_video", response_model=VideoResult)
        async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
            if not file.content_type.startswith('video/'):
                raise HTTPException(status_code=400, detail="File must be a video")
            
            video_id = str(uuid.uuid4())
            temp_dir = "temp_videos"
            temp_file_path = os.path.join(temp_dir, f"{video_id}_{file.filename}")
            
            try:
                async with aiofiles.open(temp_file_path, 'wb') as f:
                    content = await file.read()
                    await f.write(content)
                
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    executor, 
                    process_video_file, 
                    temp_file_path, 
                    video_id
                )
                
                background_tasks.add_task(cleanup_temp_file, temp_file_path)
                
                return VideoResult(**result)
                
            except Exception as e:
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)
                logger.error(f"Error processing video: {e}")
                raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")

        @fastapi_app.get("/health")
        def health_check():
            with cameras_lock, results_lock:
                return {
                    "status": "healthy",
                    "active_cameras": len(cameras),
                    "processed_results": len(results),
                    "timestamp": time.time()
                }

        self.fastapi_app = fastapi_app

        uvicorn.run(
            fastapi_app,
            host="0.0.0.0",
            port=self.port,
            log_level="info"
        )

class AnomatrixApp(L.LightningApp):
    def __init__(self):
        super().__init__()
        self.serve = FastAPIServe(
            cloud_compute=L.CloudCompute("gpu-fast"),
            port=8000
        )

    def run(self):
        pass

app = AnomatrixApp()