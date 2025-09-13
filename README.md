📹 Anomatrix – Parallel Multi-Camera Anomaly Detection System

Anomatrix is a FastAPI-based real-time anomaly detection system that can monitor multiple RTSP-enabled cameras in parallel. It leverages YOLOv8 for activity recognition and OpenCV background subtraction for crowd density analysis, generating heatmaps and detecting abnormal activities such as fighting, crawling with weapons, creeping, and more.


---

🚀 Features

🎥 Multi-Camera RTSP Streaming Support – Handles multiple camera feeds concurrently.

⚡ Parallel Processing – Uses ThreadPoolExecutor for efficient multi-threaded frame analysis.

🧠 YOLOv8 Object & Activity Detection – Detects predefined activities with configurable confidence thresholds.

👥 Crowd Density Analysis – Estimates motion-based crowd density with background subtraction.

🔥 Heatmap Generation – Produces real-time heatmaps of activity using OpenCV.

⚠️ Anomaly Detection – Flags abnormal activities based on thresholds and sudden movements.

🔄 Automatic Camera Refresh – Fetches updated RTSP streams from backend API at intervals.

📊 REST API Endpoints – Exposes camera status, detection results, and system metrics via FastAPI.

🛡️ Robust Error Handling – Includes automatic camera restarts on failures.

📝 Logging System – Logs system events and errors to both console and anomatrix.log.



---

🛠️ Tech Stack

FastAPI – REST API framework

Ultralytics YOLOv8 – Object detection & activity classification

OpenCV – Video capture, motion detection, heatmap generation

NumPy – Matrix operations

aiohttp & asyncio – Async camera fetching from backend

ThreadPoolExecutor – Parallel camera stream processing

Pydantic – Data validation & structured response models



---

⚙️ Configuration

All main settings are defined in CONFIG:
```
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
    'processing_duration_per_camera': 30,
    'max_concurrent_cameras': 5,
    'camera_restart_delay': 5
}
```

🎯 backend_url – API to fetch cameras (must return {id, url} objects).

🧠 model_path – Path to YOLOv8 trained model.

⏳ camera_refresh_interval – How often cameras are refreshed.

👥 max_concurrent_cameras – Maximum simultaneous camera streams.

📉 heatmap_decay_factor – Controls fading of heatmaps.



---

📡 API Endpoints

Root

```
GET /
```
Returns system information.

Status

```
GET /status
```
Returns active cameras, processors, uptime, and detection counts.

All Detection Results

```
GET /results
```
Returns detection results for all cameras.

Single Camera Result

```
GET /results/{camera_id}
```
Returns detection results for a specific camera.

Refresh Cameras Manually

```
POST /refresh-cameras
```
Forces camera refresh from backend API.


---

🖼️ Detection Result Format

Each detection result looks like this:

```
{
  "camera_id": 1,
  "status": "abnormal",
  "crowd_density": 0.42,
  "activity_type": "fighting",
  "threshold": 0.1,
  "heatmap": "base64_encoded_string"
}
```


---

🔧 Installation & Setup

1. Clone the repository

```
git clone https://github.com/your-username/anomatrix.git
cd anomatrix
```

2. Create & activate virtual environment

```
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

3. Install dependencies

```
pip install -r requirements.txt
```

4. Download YOLOv8 model
Place your trained YOLOv8 model at:

```
models/best_yolov8x.pt
```

5. Run the FastAPI app

```
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```



---

📝 Logs

Logs are written to anomatrix.log and console.

Includes camera connection events, detection stats, and error handling.



---

🛡️ Anomaly Detection Rules

Activities are classified as normal or abnormal based on:

🚨 Always abnormal:

fighting

crawling_with_weapon

crouching_with_weapon

walking_with_weapon


⏱️ Prolonged abnormal activity:

standing beyond 10s


⚡ Sudden movement:

walking or standing with sudden movement


👥 Crowd density threshold exceeded



---

🏗️ Project Structure

```
anomatrix/
│── main.py               # FastAPI app & core system
│── models/               # YOLOv8 models
│── anomatrix.log         # Logs
│── requirements.txt      # Dependencies
│── README.md             # Documentation
```

---

🔮 Future Improvements

📌 Web dashboard with real-time heatmaps and detections

📦 Docker containerization

☁️ Cloud deployment (Azure/AWS/GCP)

🔔 Real-time alerting system (SMS/Email/Slack)

📈 Advanced anomaly detection (Reinforcement Learning, LSTMs)



---

👨‍💻 Author

Developed by Mohamed & Team Drifters 🌀
