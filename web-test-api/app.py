from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import shutil
import uuid
from datetime import datetime
from ultralytics import YOLO
import cv2
import numpy as np
import time

app = FastAPI(title="Anomaly Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "/web-test-api/uploads"
OUTPUT_DIR = "/web-test-api/outputs"
MODELS_DIR = "models"
ABNORMAL_FRAMES_DIR = "/web-test-api/abnormal_frames"
HEATMAPS_DIR = "/web-test-api/heatmaps"

for directory in [UPLOAD_DIR, OUTPUT_DIR, ABNORMAL_FRAMES_DIR, HEATMAPS_DIR]:
    os.makedirs(directory, exist_ok=True)

processing_status = {}
processing_results = {}

class VideoProcessor:
    def __init__(self):
        try:
            self.model = YOLO(os.path.join(MODELS_DIR, "best_yolov8x.pt"), task="detect")
            self.class_names = self.model.names
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.class_names = {}
        
        self.colors = {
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
        
        # Thresholds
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

    def calculate_distance(self, point1, point2):
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def analyze_crowd_behavior(self, frame, back_sub):
        fg_mask = back_sub.apply(frame)
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        motion_pixels = cv2.countNonZero(fg_mask)
        total_pixels = frame.shape[0] * frame.shape[1]
        crowd_density = motion_pixels / total_pixels
        
        is_crowd = crowd_density > self.crowd_density_threshold
        return is_crowd, fg_mask, crowd_density

    def is_activity_abnormal(self, activity, crowd_density, sudden_movement):
        always_abnormal_activity = {"fighting", "robbery", "armed", "lying_down"}
        if activity in always_abnormal_activity:
            return True
        
        if activity in {"standing", "walking"}:
            return sudden_movement
        
        threshold = self.activity_thresholds.get(activity, 0.3)
        return crowd_density > threshold

    def detect_sudden_movement(self, prev_boxes, current_boxes):
        if not prev_boxes or not current_boxes:
            return False
        
        for prev_box, curr_box in zip(prev_boxes, current_boxes):
            prev_center = ((prev_box[0] + prev_box[2]) // 2, (prev_box[1] + prev_box[3]) // 2)
            curr_center = ((curr_box[0] + curr_box[2]) // 2, (curr_box[1] + curr_box[3]) // 2)
            
            distance = self.calculate_distance(prev_center, curr_center)
            if distance > self.proximity_threshold:
                return True
        return False

    def save_abnormal_frame(self, frame, activity, job_id):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(ABNORMAL_FRAMES_DIR, f"{job_id}_abnormal_{activity}_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        return filename

    def save_heatmap(self, heatmap, job_id, timestamp=None):
        if heatmap is None:
            return None
        
        heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_colored = cv2.applyColorMap(heatmap_normalized.astype(np.uint8), cv2.COLORMAP_JET)
        
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        filename = os.path.join(HEATMAPS_DIR, f"{job_id}_heatmap_{timestamp}.jpg")
        cv2.imwrite(filename, heatmap_colored)
        return filename

    def process_video(self, video_path: str, job_id: str):
        try:
            if self.model is None:
                raise Exception("Model not loaded")
            
            processing_status[job_id] = {
                "status": "processing",
                "progress": 0,
                "message": "Starting video processing..."
            }
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise Exception("Cannot open video file")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            output_video_path = os.path.join(OUTPUT_DIR, f"{job_id}_processed.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
            
            back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
            prev_boxes = []
            standing_duration = {}
            heatmap = None
            
            results = {
                "total_frames": total_frames,
                "abnormal_detections": [],
                "statistics": {
                    "total_abnormal_frames": 0,
                    "activities_detected": set(),
                    "max_crowd_density": 0
                },
                "output_files": {
                    "processed_video": output_video_path,
                    "abnormal_frames": [],
                    "heatmaps": []
                }
            }
            
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                progress = (frame_count / total_frames) * 100
                processing_status[job_id].update({
                    "progress": progress,
                    "message": f"Processing frame {frame_count}/{total_frames}"
                })
                
                if frame_count % 3 != 0:
                    continue
                
                frame = cv2.resize(frame, (1280, 720))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                is_crowded, fg_mask, crowd_density = self.analyze_crowd_behavior(frame, back_sub)
                
                if heatmap is None:
                    heatmap = np.zeros(fg_mask.shape, dtype=np.float32)
                heatmap += fg_mask.astype(np.float32)
                
                results["statistics"]["max_crowd_density"] = max(
                    results["statistics"]["max_crowd_density"], 
                    crowd_density
                )
                
                detection_results = self.model(frame)
                current_boxes = []
                frame_abnormal = False
                frame_activities = []
                
                sudden_movement = self.detect_sudden_movement(prev_boxes, current_boxes)
                current_time = time.time()
                
                for r in detection_results:
                    boxes = r.boxes
                    
                    for box in boxes:
                        cls_id = int(box.cls)
                        if cls_id not in self.class_names:
                            continue
                        
                        class_label = self.class_names[cls_id]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        box_id = f"{box_center[0]}_{box_center[1]}"
                        
                        if class_label == 'standing':
                            if box_id not in standing_duration:
                                standing_duration[box_id] = current_time
                        else:
                            standing_duration.pop(box_id, None)
                        
                        is_abnormal = self.is_activity_abnormal(class_label, crowd_density, sudden_movement)
                        
                        color = self.colors.get(class_label, {"normal": (255, 255, 255), "abnormal": (0, 0, 255)})
                        display_color = color["abnormal" if is_abnormal else "normal"]
                        
                        current_boxes.append((x1, y1, x2, y2, class_label))
                        frame_activities.append(class_label)
                        results["statistics"]["activities_detected"].add(class_label)
                        
                        status = "ABNORMAL" if is_abnormal else "NORMAL"
                        display_label = f"{class_label} - {status}"
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), display_color, 2)
                        cv2.putText(frame, display_label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, display_color, 2)
                        
                        if is_abnormal:
                            frame_abnormal = True
                
                cv2.putText(frame, f"Density: {crowd_density:.2f}", (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                overall_status = "ABNORMAL" if frame_abnormal else "NORMAL"
                status_color = (0, 0, 255) if frame_abnormal else (0, 255, 0)
                cv2.putText(frame, overall_status, (10, 60), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                if frame_abnormal:
                    results["statistics"]["total_abnormal_frames"] += 1
                    
                    abnormal_frame_path = self.save_abnormal_frame(frame, "_".join(frame_activities), job_id)
                    
                    detection_record = {
                        "frame_number": frame_count,
                        "timestamp": frame_count / fps,
                        "activities": frame_activities,
                        "crowd_density": crowd_density,
                        "frame_path": abnormal_frame_path
                    }
                    results["abnormal_detections"].append(detection_record)
                    results["output_files"]["abnormal_frames"].append(abnormal_frame_path)
                
                out.write(frame)
                prev_boxes = current_boxes.copy()
            
            heatmap_path = self.save_heatmap(heatmap, job_id)
            if heatmap_path:
                results["output_files"]["heatmaps"].append(heatmap_path)
            
            results["statistics"]["activities_detected"] = list(results["statistics"]["activities_detected"])
            
            cap.release()
            out.release()
            
            processing_status[job_id] = {
                "status": "completed",
                "progress": 100,
                "message": "Processing completed successfully"
            }
            
            processing_results[job_id] = results
            
        except Exception as e:
            processing_status[job_id] = {
                "status": "error",
                "progress": 0,
                "message": f"Error processing video: {str(e)}"
            }

processor = VideoProcessor()

@app.post("/upload")
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    
    if not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File must be a video")
    
    job_id = str(uuid.uuid4())
    
    file_path = os.path.join(UPLOAD_DIR, f"{job_id}_{file.filename}")
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving file: {str(e)}")
    
    processing_status[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Video uploaded successfully, processing queued"
    }
    
    background_tasks.add_task(processor.process_video, file_path, job_id)
    
    return JSONResponse({
        "job_id": job_id,
        "message": "Video uploaded successfully",
        "filename": file.filename
    })

@app.get("/status/{job_id}")
async def get_processing_status(job_id: str):
    
    if job_id not in processing_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return processing_status[job_id]

@app.get("/results/{job_id}")
async def get_processing_results(job_id: str):
    
    if job_id not in processing_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if processing_status[job_id]["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed yet")
    
    if job_id not in processing_results:
        raise HTTPException(status_code=404, detail="Results not found")
    
    return processing_results[job_id]

@app.get("/download/{job_id}/video")
async def download_processed_video(job_id: str):
    
    if job_id not in processing_results:
        raise HTTPException(status_code=404, detail="Results not found")
    
    video_path = processing_results[job_id]["output_files"]["processed_video"]
    
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Processed video not found")
    
    return FileResponse(video_path, filename=f"{job_id}_processed.mp4")

@app.get("/download/{job_id}/frame/{frame_index}")
async def download_abnormal_frame(job_id: str, frame_index: int):
    
    if job_id not in processing_results:
        raise HTTPException(status_code=404, detail="Results not found")
    
    abnormal_frames = processing_results[job_id]["output_files"]["abnormal_frames"]
    
    if frame_index >= len(abnormal_frames):
        raise HTTPException(status_code=404, detail="Frame not found")
    
    frame_path = abnormal_frames[frame_index]
    
    if not os.path.exists(frame_path):
        raise HTTPException(status_code=404, detail="Frame file not found")
    
    return FileResponse(frame_path)

@app.get("/download/{job_id}/heatmap")
async def download_heatmap(job_id: str):
    
    if job_id not in processing_results:
        raise HTTPException(status_code=404, detail="Results not found")
    
    heatmaps = processing_results[job_id]["output_files"]["heatmaps"]
    
    if not heatmaps:
        raise HTTPException(status_code=404, detail="Heatmap not found")
    
    heatmap_path = heatmaps[0]
    
    if not os.path.exists(heatmap_path):
        raise HTTPException(status_code=404, detail="Heatmap file not found")
    
    return FileResponse(heatmap_path)

@app.get("/jobs")
async def list_jobs():
    return {
        "jobs": [
            {
                "job_id": job_id,
                "status": status["status"],
                "progress": status["progress"],
                "message": status["message"]
            }
            for job_id, status in processing_status.items()
        ]
    }

@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    
    if job_id not in processing_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    processing_status.pop(job_id, None)
    results = processing_results.pop(job_id, None)
    
    try:
        upload_files = [f for f in os.listdir(UPLOAD_DIR) if f.startswith(job_id)]
        for f in upload_files:
            os.remove(os.path.join(UPLOAD_DIR, f))
        
        if results:
            output_files = results["output_files"]
            
            if os.path.exists(output_files["processed_video"]):
                os.remove(output_files["processed_video"])
            
            for frame_path in output_files["abnormal_frames"]:
                if os.path.exists(frame_path):
                    os.remove(frame_path)
            
            for heatmap_path in output_files["heatmaps"]:
                if os.path.exists(heatmap_path):
                    os.remove(heatmap_path)
        
    except Exception as e:
        print(f"Error cleaning up files for job {job_id}: {e}")
    
    return {"message": "Job deleted successfully"}

@app.get("/")
async def root():
    return {
        "message": "Anomatrix API", 
        "version": "1.0.0",
        "endpoints": {
            "upload": "/upload - Upload video for processing",
            "status": "/status/{job_id} - Check processing status",
            "results": "/results/{job_id} - Get processing results",
            "download_video": "/download/{job_id}/video - Download processed video",
            "download_frame": "/download/{job_id}/frame/{frame_index} - Download abnormal frame",
            "download_heatmap": "/download/{job_id}/heatmap - Download heatmap",
            "list_jobs": "/jobs - List all jobs",
            "delete_job": "/jobs/{job_id} - Delete job and files"
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)