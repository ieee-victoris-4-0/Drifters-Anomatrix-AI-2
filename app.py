from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ultralytics import YOLO
import cv2
import numpy as np
import threading
import time
import os
import base64
import requests

app = FastAPI()

model = YOLO("models/best_yolov8x.pt", task="detect")

cameras = {}
results = {}

os.makedirs("heatmaps", exist_ok=True)

BACKEND_API_URL = "http://drifters.runasp.net/api/Home/rtsp"

class CameraResult(BaseModel):
    camera_id: int
    status: str
    crowd_density: float
    activity_type: str
    threshold: float
    heatmap: str

def get_cameras_from_backend():
    try:
        response = requests.get(BACKEND_API_URL, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Failed to fetch cameras: {response.status_code}")
            return []
    except Exception as e:
        print(f"Error fetching cameras: {e}")
        return []

def process_camera(camera_id, rtsp_url):
    cap = cv2.VideoCapture(rtsp_url)
    heatmap = None
    backSub = cv2.createBackgroundSubtractorMOG2()
    
    while cameras.get(camera_id, {}).get('active', False):
        ret, frame = cap.read()
        if not ret:
            time.sleep(1)
            continue
            
        frame = cv2.resize(frame, (1280, 720))
        
        fgMask = backSub.apply(frame)
        motion_pixels = cv2.countNonZero(fgMask)
        total_pixels = frame.shape[0] * frame.shape[1]
        crowd_density = round(motion_pixels / total_pixels, 3)
        
        if heatmap is None:
            heatmap = np.zeros(fgMask.shape, dtype=np.float32)
        heatmap += fgMask.astype(np.float32)
        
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
        
        heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)
        _, buffer = cv2.imencode('.jpg', heatmap_colored)
        heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
        
        results[camera_id] = {
            "camera_id": camera_id,
            "status": status,
            "crowd_density": crowd_density,
            "activity_type": activity_type,
            "threshold": round(threshold, 3),
            "heatmap": heatmap_b64
        }
        
        time.sleep(1)
    
    cap.release()

def update_cameras_from_backend():
    camera_data = get_cameras_from_backend()
    
    if not camera_data:
        return
    
    current_cameras = []
    for cam in camera_data:
        camera_id = cam.get('id')
        rtsp_url = cam.get('rtsp')
        
        if camera_id and rtsp_url:
            current_cameras.append((camera_id, rtsp_url))
    
    current_ids = [cam_id for cam_id, _ in current_cameras]
    for cam_id in list(cameras.keys()):
        if cam_id not in current_ids:
            cameras[cam_id]['active'] = False
            del cameras[cam_id]
            print(f"Removed camera {cam_id}")
    
    for camera_id, rtsp_url in current_cameras:
        if camera_id not in cameras:
            cameras[camera_id] = {'rtsp_url': rtsp_url, 'active': True}
            thread = threading.Thread(target=process_camera, 
                                    args=(camera_id, rtsp_url), 
                                    daemon=True)
            thread.start()
            print(f"Added camera {camera_id}")

def background_camera_updater():
    while True:
        try:
            update_cameras_from_backend()
            time.sleep(30)
        except Exception as e:
            print(f"Error in background updater: {e}")
            time.sleep(30)

@app.on_event("startup")
async def startup_event():
    update_cameras_from_backend()
    
    thread = threading.Thread(target=background_camera_updater, daemon=True)
    thread.start()
    print("Started automatic camera fetching from backend")

@app.get("/")
def root():
    return {"message": "Anomatrix"}

@app.get("/results")
def get_all_results():
    return list(results.values())

@app.get("/results/{camera_id}")
def get_camera_result(camera_id: int):
    if camera_id not in results:
        raise HTTPException(status_code=404, detail="Camera not found")
    return results[camera_id]

@app.get("/cameras")
def get_active_cameras():
    return {
        "active_cameras": list(cameras.keys()),
        "count": len(cameras)
    }

@app.post("/refresh_cameras")
def refresh_cameras():
    update_cameras_from_backend()
    return {"message": f"Refreshed cameras. Now processing {len(cameras)} cameras"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)