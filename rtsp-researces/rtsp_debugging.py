#!/usr/bin/env python3
"""
RTSP Connection Debug Tool
Independent script to diagnose RTSP streaming issues before integrating with FastAPI

Usage:
    python rtsp_debug_tool.py rtsp://username:password@192.168.1.100:554/stream
    python rtsp_debug_tool.py --test-all rtsp://cam1 rtsp://cam2 rtsp://cam3
"""

import cv2
import os
import time
import sys
import argparse
import socket
import urllib.parse
import threading
import queue
from typing import List, Dict, Optional, Tuple


def configure_opencv_environment(transport="tcp"):
    """Configure OpenCV environment for RTSP"""
    if transport == "tcp":
        rtsp_options = [
            "rtsp_transport;tcp",
            "rtsp_flags;prefer_tcp", 
            "stimeout;10000000",
            "buffer_size;1024000",
            "max_delay;500000",
            "fflags;nobuffer",
            "flags;low_delay",
            "probesize;32",
            "analyzeduration;1000000"
        ]
    else:  # UDP
        rtsp_options = [
            "rtsp_transport;udp",
            "stimeout;10000000",
            "max_delay;500000", 
            "fflags;nobuffer",
            "flags;low_delay"
        ]
    
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(rtsp_options)
    print(f"✓ Configured OpenCV for {transport.upper()} transport")
    print(f"  Options: {os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']}")


def test_network_connectivity(rtsp_url: str) -> Dict[str, any]:
    """Test basic network connectivity to RTSP server"""
    print("\n" + "="*60)
    print("NETWORK CONNECTIVITY TEST")
    print("="*60)
    
    try:
        parsed = urllib.parse.urlparse(rtsp_url)
        host = parsed.hostname
        port = parsed.port or 554
        
        print(f"Testing connection to {host}:{port}")
        
        # Test port connectivity
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10)
        result = sock.connect_ex((host, port))
        sock.close()
        
        port_accessible = result == 0
        print(f"Port {port} accessible: {'✓ YES' if port_accessible else '✗ NO'}")
        
        # Test RTSP OPTIONS command
        rtsp_response = test_rtsp_options(host, port)
        
        return {
            'host': host,
            'port': port,
            'port_accessible': port_accessible,
            'rtsp_response': rtsp_response
        }
        
    except Exception as e:
        print(f"✗ Network test failed: {e}")
        return {'error': str(e)}


def test_rtsp_options(host: str, port: int) -> bool:
    """Send RTSP OPTIONS command to test server response"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10)
        sock.connect((host, port))
        
        options_request = f"OPTIONS rtsp://{host}:{port}/ RTSP/1.0\r\nCSeq: 1\r\n\r\n"
        sock.send(options_request.encode())
        
        response = sock.recv(1024).decode()
        sock.close()
        
        success = "200 OK" in response
        print(f"RTSP OPTIONS response: {'✓ OK' if success else '✗ FAILED'}")
        if response:
            print(f"  Response: {response.split('')[0]}")
        
        return success
        
    except Exception as e:
        print(f"RTSP OPTIONS failed: {e}")
        return False


def check_opencv_capabilities():
    """Check OpenCV build and capabilities"""
    print("\n" + "="*60) 
    print("OPENCV CAPABILITIES CHECK")
    print("="*60)
    
    print(f"OpenCV Version: {cv2.__version__}")
    
    build_info = cv2.getBuildInformation()
    
    # Check critical components
    components = {
        'FFMPEG': 'FFMPEG' in build_info,
        'GStreamer': 'GStreamer' in build_info, 
        'Video I/O': 'Video I/O' in build_info
    }
    
    for component, available in components.items():
        status = "✓ Available" if available else "✗ Missing"
        print(f"{component}: {status}")
    
    # Check video backends
    backends = []
    if hasattr(cv2, 'CAP_FFMPEG'):
        backends.append('CAP_FFMPEG')
    if hasattr(cv2, 'CAP_GSTREAMER'):
        backends.append('CAP_GSTREAMER')
    
    print(f"Available backends: {', '.join(backends) if backends else 'None'}")
    
    return components['FFMPEG']


def test_basic_connection(rtsp_url: str, transport: str = "tcp") -> Dict[str, any]:
    """Test basic OpenCV VideoCapture connection"""
    print(f"\n" + "="*60)
    print(f"BASIC CONNECTION TEST ({transport.upper()})")
    print("="*60)
    
    configure_opencv_environment(transport)
    
    try:
        print(f"Attempting to connect to: {rtsp_url}")
        start_time = time.time()
        
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        connection_time = time.time() - start_time
        
        is_opened = cap.isOpened()
        print(f"Connection opened: {'✓ YES' if is_opened else '✗ NO'} ({connection_time:.2f}s)")
        
        if not is_opened:
            cap.release()
            return {
                'transport': transport,
                'connected': False,
                'connection_time': connection_time,
                'error': 'Failed to open VideoCapture'
            }
        
        # Get stream properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Stream properties: {width}x{height} @ {fps:.1f} FPS")
        
        cap.release()
        
        return {
            'transport': transport,
            'connected': True,
            'connection_time': connection_time,
            'width': width,
            'height': height,
            'fps': fps
        }
        
    except Exception as e:
        print(f"Connection failed: {e}")
        return {
            'transport': transport,
            'connected': False,
            'error': str(e)
        }


def test_frame_reading(rtsp_url: str, transport: str = "tcp", num_frames: int = 10) -> Dict[str, any]:
    """Test reading multiple frames from RTSP stream"""
    print(f"\n" + "="*60)
    print(f"FRAME READING TEST ({transport.upper()})")
    print("="*60)
    
    configure_opencv_environment(transport)
    
    try:
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            return {'error': 'Failed to open capture'}
        
        # Set minimal buffering
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        successful_reads = 0
        frame_times = []
        frame_shapes = []
        
        print(f"Reading {num_frames} test frames...")
        
        for i in range(num_frames):
            start_time = time.time()
            ret, frame = cap.read()
            read_time = time.time() - start_time
            
            if ret and frame is not None and frame.size > 0:
                successful_reads += 1
                frame_times.append(read_time)
                frame_shapes.append(frame.shape)
                print(f"  Frame {i+1}: ✓ OK {frame.shape} ({read_time*1000:.1f}ms)")
            else:
                print(f"  Frame {i+1}: ✗ FAILED")
            
            time.sleep(0.1)  # Small delay
        
        cap.release()
        
        success_rate = successful_reads / num_frames
        avg_read_time = sum(frame_times) / len(frame_times) if frame_times else 0
        
        print(f"\nResults:")
        print(f"  Success rate: {successful_reads}/{num_frames} ({success_rate:.1%})")
        print(f"  Average read time: {avg_read_time*1000:.1f}ms")
        
        return {
            'transport': transport,
            'successful_reads': successful_reads,
            'total_frames': num_frames,
            'success_rate': success_rate,
            'avg_read_time': avg_read_time,
            'frame_shapes': frame_shapes[:3]  # First 3 shapes
        }
        
    except Exception as e:
        print(f"Frame reading test failed: {e}")
        return {'error': str(e)}


def test_continuous_streaming(rtsp_url: str, duration: int = 30, transport: str = "tcp"):
    """Test continuous streaming for specified duration"""
    print(f"\n" + "="*60)
    print(f"CONTINUOUS STREAMING TEST ({duration}s, {transport.upper()})")
    print("="*60)
    
    configure_opencv_environment(transport)
    
    try:
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            print("Failed to open capture")
            return
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        start_time = time.time()
        frame_count = 0
        failed_reads = 0
        last_print = start_time
        
        print(f"Streaming for {duration} seconds... (Press Ctrl+C to stop)")
        print("Time | Frames | Failed | FPS | Status")
        print("-" * 45)
        
        try:
            while time.time() - start_time < duration:
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    frame_count += 1
                else:
                    failed_reads += 1
                
                # Print status every 5 seconds
                current_time = time.time()
                if current_time - last_print >= 5:
                    elapsed = current_time - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    status = "✓ OK" if failed_reads == 0 else f"⚠ {failed_reads} fails"
                    
                    print(f"{elapsed:4.0f}s | {frame_count:6d} | {failed_reads:6d} | {fps:4.1f} | {status}")
                    last_print = current_time
        
        except KeyboardInterrupt:
            print("\nStopped by user")
        
        cap.release()
        
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        success_rate = frame_count / (frame_count + failed_reads) if (frame_count + failed_reads) > 0 else 0
        
        print(f"\nFinal Results:")
        print(f"  Duration: {elapsed:.1f}s")
        print(f"  Frames received: {frame_count}")
        print(f"  Failed reads: {failed_reads}")
        print(f"  Average FPS: {fps:.2f}")
        print(f"  Success rate: {success_rate:.1%}")
        
    except Exception as e:
        print(f"✗ Continuous streaming test failed: {e}")


def test_threaded_capture(rtsp_url: str, duration: int = 30):
    """Test threaded capture approach"""
    print(f"\n" + "="*60)
    print(f"THREADED CAPTURE TEST ({duration}s)")
    print("="*60)
    
    class ThreadedCapture:
        def __init__(self, rtsp_url):
            self.rtsp_url = rtsp_url
            self.frame_queue = queue.Queue(maxsize=2)
            self.capture_thread = None
            self.running = False
            self.stats = {'frames': 0, 'failures': 0}
        
        def start(self):
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_frames)
            self.capture_thread.daemon = True
            self.capture_thread.start()
        
        def stop(self):
            self.running = False
            if self.capture_thread:
                self.capture_thread.join(timeout=2)
        
        def _capture_frames(self):
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            while self.running:
                ret, frame = cap.read()
                if ret and frame is not None:
                    self.stats['frames'] += 1
                    # Add to queue (non-blocking)
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        # Remove old frame and add new
                        try:
                            self.frame_queue.get_nowait()
                            self.frame_queue.put_nowait(frame)
                        except queue.Empty:
                            pass
                else:
                    self.stats['failures'] += 1
            
            cap.release()
        
        def get_frame(self):
            try:
                return self.frame_queue.get_nowait()
            except queue.Empty:
                return None
    
    configure_opencv_environment("tcp")
    
    capture = ThreadedCapture(rtsp_url)
    capture.start()
    
    start_time = time.time()
    processed_frames = 0
    last_print = start_time
    
    print("Testing threaded capture... (Press Ctrl+C to stop)")
    print("Time | Captured | Processed | Queue | FPS")
    print("-" * 45)
    
    try:
        while time.time() - start_time < duration:
            frame = capture.get_frame()
            if frame is not None:
                processed_frames += 1
                # Simulate processing
                time.sleep(0.01)
            else:
                time.sleep(0.01)
            
            # Print status
            current_time = time.time()
            if current_time - last_print >= 5:
                elapsed = current_time - start_time
                fps = processed_frames / elapsed if elapsed > 0 else 0
                queue_size = capture.frame_queue.qsize()
                
                print(f"{elapsed:4.0f}s | {capture.stats['frames']:8d} | {processed_frames:9d} | {queue_size:5d} | {fps:4.1f}")
                last_print = current_time
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    capture.stop()
    
    elapsed = time.time() - start_time
    fps = processed_frames / elapsed if elapsed > 0 else 0
    
    print(f"\nThreaded Capture Results:")
    print(f"  Duration: {elapsed:.1f}s")
    print(f"  Frames captured: {capture.stats['frames']}")
    print(f"  Frames processed: {processed_frames}")
    print(f"  Failed reads: {capture.stats['failures']}")
    print(f"  Processing FPS: {fps:.2f}")


def comprehensive_test(rtsp_url: str):
    """Run comprehensive RTSP diagnostics"""
    print("="*60)
    print("COMPREHENSIVE RTSP DIAGNOSTICS")
    print(f"Testing: {rtsp_url}")
    print("="*60)
    
    # 1. Check OpenCV capabilities
    ffmpeg_available = check_opencv_capabilities()
    
    if not ffmpeg_available:
        print("\nWARNING: OpenCV not built with FFMPEG support!")
        print("   This may cause RTSP streaming issues.")
    
    # 2. Test network connectivity
    network_result = test_network_connectivity(rtsp_url)
    if 'error' in network_result:
        print("\n✗ Network connectivity failed. Cannot continue.")
        return
    
    # 3. Test basic connections with both TCP and UDP
    tcp_result = test_basic_connection(rtsp_url, "tcp")
    udp_result = test_basic_connection(rtsp_url, "udp")
    
    if tcp_result.get('connected', False):
        best_transport = "tcp"
        print(f"\nTCP connection successful")
    elif udp_result.get('connected', False):
        best_transport = "udp"
        print(f"\nUDP connection successful")
    else:
        print(f"\nBoth TCP and UDP connections failed")
        return
    
    # 4. Test frame reading
    frame_result = test_frame_reading(rtsp_url, best_transport)
    
    if frame_result.get('success_rate', 0) < 0.8:
        print(f"\nWARNING: Low frame reading success rate ({frame_result.get('success_rate', 0):.1%})")
    
    # 5. Generate recommendations
    print(f"\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    print(f"Use {best_transport.upper()} transport")
    print(f"Environment variable:")
    
    if best_transport == "tcp":
        print("   os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|rtsp_flags;prefer_tcp|stimeout;10000000'")
    else:
        print("   os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;udp|stimeout;10000000'")
    
    if frame_result.get('success_rate', 0) < 0.9:
        print("Consider implementing:")
        print("   - Robust reconnection logic")
        print("   - Threaded capture")
        print("   - Frame validation")
    
    print(f"\nTest completed for {rtsp_url}")


def main():
    parser = argparse.ArgumentParser(description="RTSP Connection Debug Tool")
    parser.add_argument("rtsp_url", help="RTSP URL to test")
    parser.add_argument("--transport", choices=["tcp", "udp", "both"], default="both",
                       help="Transport protocol to test")
    parser.add_argument("--frames", type=int, default=10,
                       help="Number of frames to test")
    parser.add_argument("--duration", type=int, default=30,
                       help="Duration for continuous tests (seconds)")
    parser.add_argument("--test", choices=["network", "connection", "frames", "continuous", "threaded", "all"],
                       default="all", help="Specific test to run")
    
    args = parser.parse_args()
    
    if args.test == "all":
        comprehensive_test(args.rtsp_url)
    elif args.test == "network":
        test_network_connectivity(args.rtsp_url)
    elif args.test == "connection":
        if args.transport == "both":
            test_basic_connection(args.rtsp_url, "tcp")
            test_basic_connection(args.rtsp_url, "udp")
        else:
            test_basic_connection(args.rtsp_url, args.transport)
    elif args.test == "frames":
        if args.transport == "both":
            test_frame_reading(args.rtsp_url, "tcp", args.frames)
            test_frame_reading(args.rtsp_url, "udp", args.frames)
        else:
            test_frame_reading(args.rtsp_url, args.transport, args.frames)
    elif args.test == "continuous":
        transport = "tcp" if args.transport == "both" else args.transport
        test_continuous_streaming(args.rtsp_url, args.duration, transport)
    elif args.test == "threaded":
        test_threaded_capture(args.rtsp_url, args.duration)


if __name__ == "__main__":
    main()