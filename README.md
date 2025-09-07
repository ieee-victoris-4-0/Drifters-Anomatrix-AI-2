# Real-Time Anomaly Detection API Documentation

## Overview

This API provides real-time video stream processing for anomaly detection using YOLO object detection. It can handle multiple camera streams simultaneously and detect abnormal activities in real-time.

## Features

- **Multi-camera support**: Handle multiple RTSP streams concurrently
- **Real-time processing**: Process video frames and detect anomalies in real-time
- **YOLO-based detection**: Uses YOLOv8 for accurate object detection
- **Abnormal activity classification**: Identifies various abnormal behaviors
- **Crowd density analysis**: Analyzes crowd behavior and density
- **RESTful API**: Easy integration with web and mobile applications
- **Streaming responses**: Real-time data streaming for live monitoring

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for better performance)
- YOLO model file (`models/best_yolov8x.pt`)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/ieee-victoris-4-0/Drifters-Anomatrix-AI.git
   cd Drifters-Anomatrix-AI
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Create required directories**
   ```bash
   mkdir models outputs
   ```

4. **Place your YOLO model**
   - Copy your `best_yolov8x.pt` file to the `models/` directory

5. **Run the API**
   ```bash
   python main.py
   ```

   Or using uvicorn directly:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

## API Endpoints

### 1. Start Camera Stream

**Endpoint:** `POST /start_stream`

**Description:** Initialize and start processing a camera stream.

**Request Body:**
```json
{
  "cam_id": "camera_001",
  "rtsp_url": "rtsp://192.168.1.100:554/stream"
}
```

**Response:**
```json
{
  "message": "Stream camera_001 started successfully"
}
```

**Status Codes:**
- `200`: Stream started successfully
- `400`: Stream already exists or invalid parameters
- `500`: Internal server error

### 2. Stop Camera Stream

**Endpoint:** `DELETE /stop_stream/{cam_id}`

**Description:** Stop processing a specific camera stream.

**Parameters:**
- `cam_id` (path): Camera identifier

**Response:**
```json
{
  "message": "Stream camera_001 stopped successfully"
}
```

**Status Codes:**
- `200`: Stream stopped successfully
- `404`: Stream not found
- `500`: Internal server error

### 3. Get Stream Status

**Endpoint:** `GET /stream_status/{cam_id}`

**Description:** Get the latest detection results for a specific camera.

**Parameters:**
- `cam_id` (path): Camera identifier

**Response:**
```json
{
  "timestamp": "2025-01-15T10:30:45.123456",
  "status": "ABNORMAL",
  "detections": [
    {
      "class_name": "fighting",
      "confidence": 0.95,
      "is_abnormal": true
    },
    {
      "class_name": "walking",
      "confidence": 0.87,
      "is_abnormal": false
    }
  ],
  "crowd_density": 0.45
}
```

**Status Codes:**
- `200`: Success
- `404`: Stream not found
- `500`: Internal server error

### 4. List Active Streams

**Endpoint:** `GET /active_streams`

**Description:** Get a list of all currently active camera streams.

**Response:**
```json
{
  "active_streams": ["camera_001", "camera_002", "camera_003"],
  "total_count": 3
}
```

### 5. Stream Real-time Results

**Endpoint:** `GET /stream_results/{cam_id}`

**Description:** Get real-time streaming results for a camera (Server-Sent Events).

**Parameters:**
- `cam_id` (path): Camera identifier

**Response:** Server-Sent Events stream
```
data: {"timestamp": "2025-01-15T10:30:45", "status": "NORMAL", "detections": [], "crowd_density": 0.12}

data: {"timestamp": "2025-01-15T10:30:46", "status": "ABNORMAL", "detections": [{"class_name": "fighting", "confidence": 0.95, "is_abnormal": true}], "crowd_density": 0.45}
```

## Data Models

### CameraRequest
```json
{
  "cam_id": "string",      // Unique camera identifier
  "rtsp_url": "string"     // RTSP stream URL
}
```

### DetectionResult
```json
{
  "class_name": "string",  // Detected activity class
  "confidence": "float",   // Detection confidence (0-1)
  "is_abnormal": "boolean" // Whether the activity is abnormal
}
```

### StreamResponse
```json
{
  "timestamp": "string",           // ISO format timestamp
  "status": "string",              // "NORMAL" or "ABNORMAL"
  "detections": [DetectionResult], // List of detected activities
  "crowd_density": "float"         // Crowd density value (0-1)
}
```

## Supported Activity Classes

### Normal Activities
- **Walking**: Regular pedestrian movement
- **Standing**: Stationary person
- **Cycling**: Bicycle riding
- **Motor bike**: Motorcycle riding
- **Crouching**: Person in crouched position

### Potentially Abnormal Activities
- **Creeping**: Suspicious movement patterns
- **Crawling**: Person crawling (context-dependent)
- **Walking with weapon**: Armed pedestrian
- **Crouching with weapon**: Armed person in crouched position
- **Crawling with weapon**: Armed person crawling

### Always Abnormal Activities
- **Fighting**: Physical altercation
- **Robbery**: Theft or robbery activity
- **Lying down**: Person lying on ground
- **Armed**: Generic weapon detection

## Abnormality Detection Logic

The system determines abnormal activities based on several factors:

1. **Always Abnormal**: Fighting, robbery, lying down, armed activities
2. **Context-dependent**: Activities become abnormal based on:
   - Crowd density thresholds
   - Sudden movement detection
   - Duration of activity (for standing)
   - Proximity of multiple people

## Integration Examples

### Python Client Example

```python
import requests
import json

# Start a camera stream
response = requests.post("http://localhost:8000/start_stream", json={
    "cam_id": "camera_001",
    "rtsp_url": "rtsp://192.168.1.100:554/stream"
})

# Get latest status
status = requests.get("http://localhost:8000/stream_status/camera_001")
print(json.dumps(status.json(), indent=2))

# Stop the stream
requests.delete("http://localhost:8000/stop_stream/camera_001")
```

### Flutter/Dart Integration

```dart
import 'dart:convert';
import 'package:http/http.dart' as http;

class AnomalyDetectionService {
  final String baseUrl = 'http://your-api-server:8000';
  
  Future<void> startStream(String camId, String rtspUrl) async {
    final response = await http.post(
      Uri.parse('$baseUrl/start_stream'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'cam_id': camId,
        'rtsp_url': rtspUrl,
      }),
    );
    
    if (response.statusCode != 200) {
      throw Exception('Failed to start stream');
    }
  }
  
  Future<Map<String, dynamic>> getStreamStatus(String camId) async {
    final response = await http.get(
      Uri.parse('$baseUrl/stream_status/$camId'),
    );
    
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    } else {
      throw Exception('Failed to get stream status');
    }
  }
  
  Future<void> stopStream(String camId) async {
    final response = await http.delete(
      Uri.parse('$baseUrl/stop_stream/$camId'),
    );
    
    if (response.statusCode != 200) {
      throw Exception('Failed to stop stream');
    }
  }
}
```

## Performance Considerations

### Hardware Requirements

- **CPU**: Multi-core processor (Intel i7 or AMD Ryzen 7+)
- **GPU**: NVIDIA GPU with CUDA support (RTX 3060 or better recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: SSD recommended for model loading

### Optimization Tips

1. **Frame Skipping**: The system processes every 3rd frame by default
2. **Resolution**: Frames are resized to 1280x720 for processing
3. **Concurrent Streams**: Limit concurrent streams based on hardware capacity
4. **Memory Management**: Streams automatically clean up resources when stopped

### Scaling

For production environments:

1. **Load Balancing**: Use multiple API instances behind a load balancer
2. **Database Integration**: Store detection results in a database
3. **Message Queue**: Use Redis or RabbitMQ for handling multiple requests
4. **Monitoring**: Implement health checks and monitoring

## Error Handling

The API provides comprehensive error handling:

- **400 Bad Request**: Invalid input parameters
- **404 Not Found**: Stream not found
- **500 Internal Server Error**: Server-side processing errors

All errors include descriptive messages to help with debugging.

## Security Considerations

1. **Authentication**: Add JWT or API key authentication for production
2. **Rate Limiting**: Implement rate limiting to prevent abuse
3. **Input Validation**: RTSP URLs are validated before processing
4. **Network Security**: Use HTTPS in production environments

## Troubleshooting

### Common Issues

1. **Stream Won't Start**
   - Verify RTSP URL is accessible
   - Check network connectivity
   - Ensure camera supports the RTSP protocol

2. **Poor Performance**
   - Reduce number of concurrent streams
   - Ensure GPU drivers are installed
   - Check system resources (CPU/Memory)

3. **No Detections**
   - Verify YOLO model file exists in models/ directory
   - Check model compatibility
   - Ensure proper lighting in camera feed

## API Documentation

Once running, visit `http://localhost:8000/docs` for interactive API documentation (Swagger UI).
