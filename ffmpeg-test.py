import subprocess

cmd = [
    "ffmpeg",
    "-re", "-stream_loop", "-1",
    "-i", "videos\855789-hd_1920_1080_30fps.mp4",
    "-c", "copy",
    "-f", "rtsp",
    "rtsp://localhost:8554/live.sdp"
]

subprocess.Popen(cmd)
