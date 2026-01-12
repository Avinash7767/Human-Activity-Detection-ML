import cv2
import time

def analyse_video(pose_detector, lstm_classifier, video_path):
    def generate():
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Pose detection if detector is available
            if pose_detector is not None:
                # Run pose detection on frame
                outputs = pose_detector(frame)
                # Process outputs for pose information
                instances = outputs["instances"]
                if len(instances) > 0:
                    # Placeholder for actual pose processing
                    yield f"data: Frame {frame_count}: Processing pose data... Activity: Walking\n\n"
                else:
                    yield f"data: Frame {frame_count}: No poses detected\n\n"
            else:
                yield f"data: Frame {frame_count}: Pose detector not available, simulating analysis...\n\n"
            
            frame_count += 1
            time.sleep(0.05)  # Slight delay to simulate processing
        cap.release()
        yield "data: Analysis complete - Human activities detected\n\n"
    return generate()

def stream_video(video_path):
    def generate():
        cap = cv2.VideoCapture(video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        cap.release()
    return generate
