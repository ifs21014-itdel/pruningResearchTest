import cv2
import numpy as np
import psutil
import os
import time
import signal
import sys
import gc
import threading
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.models import load_model
from queue import Queue

class EmotionDetector:
    def __init__(self, model_path, cascade_path):
        print("Initializing Emotion Detector...")
        
        # Configure TensorFlow for performance
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(4)
        tf.config.set_soft_device_placement(True)
        
        
        # ini hanya test, dan ternyata tensorflow tidak mendukung untuk GPU NVIDIA
        gpus = tf.config.experimental.list_physical_devices('GPU')
        print(f"Jumlah GPU yang terdeteksi: {len(gpus)}")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"GPU acceleration enabled with {len(gpus)} devices")
            except RuntimeError as e:
                print(f"GPU configuration error: {e}")
        
        # Process for memory tracking
        self.process = psutil.Process(os.getpid())
        self.initial_memory = self.get_memory_usage()
        print(f"Initial memory usage: {self.initial_memory:.2f} MB")
        
        # Load model based on file extension
        self.model_path = model_path
        if model_path.endswith('.tflite'):
            self.initialize_tflite_model(model_path)
        else:
            self.initialize_keras_model(model_path)
        
        # Load optimized yunet face detector - disiini tidak jadi digunakan karna kurang optimal
        if os.path.exists("face_detection_yunet_2023mar.onnx"):
            # YuNet face detector (faster and more accurate)
            self.face_detector = cv2.FaceDetectorYN.create(
                "face_detection_yunet_2023mar.onnx",
                "",
                (320, 320),
                0.9,  # Score threshold
                0.3,  # NMS threshold
                5000  # Top K
            )
            self.use_yunet = True
            print("Using YuNet face detector (faster)")
        else:
            # Fallback untuk cascade classifier
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            self.use_yunet = False
            print("Using Haar Cascade face detector")
        
        # Emotion labels
        self.emotions = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprise']
        
        # 1. buat list kosong buat nyimpan waktu pemrosesan, nilai Frames Per Second (FPS), penggunaan memori
        self.frame_times = []
        self.fps_values = []
        self.memory_usage = []
        
        # Create queues for threading
        self.frame_queue = Queue(maxsize=2)
        self.result_queue = Queue(maxsize=2)
        
        # Multithreading for prediction
        self.prediction_thread = None
        self.prediction_running = False
        
        # Variabel untuk menyimpan waktu frame sebelumnya, digunakan dalam perhitungan FPS. Diinisialisasi ke 0
        self.prev_frame_time = 0
        # 
        self.fps = 0
        
        # Last detected faces (for smoother display when detection fails)
        self.last_faces = []
        self.face_timeout = 0.5  # seconds to keep displaying a face if detection fails
        self.last_face_time = time.time()
        
        # Signal handler
        signal.signal(signal.SIGINT, self.signal_handler)
        
        # Garbage collection
        gc.collect()
        print("Initialization complete.")
    
    def initialize_keras_model(self, model_path):
        """Initialize Keras model with optimizations"""
        print(f"Loading Keras model from {model_path}...")
        
        # Use mixed precision for faster inference
        try:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
            print("Mixed precision (float16) enabled")
        except:
            print("Mixed precision not supported, using default precision")
        
        self.model = load_model(model_path)
        self.model_type = 'keras'
        
        # Warmup the model
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        for _ in range(3):
            self.model.predict(dummy_input, verbose=0)
        
        # Get model size
        self.model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"Keras model loaded: {self.model_size_mb:.2f} MB")

    def initialize_tflite_model(self, model_path):
        """Initialize TFLite model with optimizations"""
        print(f"Loading TFLite model from {model_path}...")
        
        # Configure Interpreter for best performance
        self.interpreter = tf.lite.Interpreter(
            model_path=model_path,
            num_threads=4  # Use multiple threads for inference
        )
        self.interpreter.allocate_tensors()
        
        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.model_type = 'tflite'
        
        # Get input shape
        self.input_shape = self.input_details[0]['shape'][1:3]
        print(f"TFLite input shape: {self.input_shape}")
        
        # Warmup
        dummy_input = np.zeros(self.input_details[0]['shape'], dtype=np.float32)
        self.interpreter.set_tensor(self.input_details[0]['index'], dummy_input)
        for _ in range(3):
            self.interpreter.invoke()
        
        # Get model size
        self.model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"TFLite model loaded: {self.model_size_mb:.2f} MB")
    
    def get_memory_usage(self):
        """Get current memory usage in MB"""
        return self.process.memory_info().rss / (1024 * 1024)
    
    def signal_handler(self, sig, frame):
        """Handle interrupt signal (Ctrl+C)"""
        print("\nShutting down...")
        self.running = False
    
    def start_prediction_thread(self):
        """Start the prediction thread for parallel processing"""
        self.prediction_running = True
        self.prediction_thread = threading.Thread(target=self.prediction_worker)
        self.prediction_thread.daemon = True
        self.prediction_thread.start()
    
    def prediction_worker(self):
        """Worker thread for face detection and emotion prediction"""
        while self.prediction_running:
            try:
                if not self.frame_queue.empty():
                    frame_data = self.frame_queue.get()
                    frame_id, frame = frame_data
                    
                    #2. Saat mendeteksi dan memprediksi emosi, program mencatat waktunya :
                    start_time = time.time()
                    faces, emotions, confidences = self.detect_and_predict(frame)
                    processing_time = time.time() - start_time
                    
                    # Put results in queue
                    self.result_queue.put((frame_id, faces, emotions, confidences, processing_time))
                    
                    #3. Waktu pemrosesan disimpan ke dalam list frame_times
                    self.frame_times.append(processing_time)
                else:
                    # Short sleep to prevent CPU overload when queue is empty
                    time.sleep(0.001)
            except Exception as e:
                print(f"Error in prediction thread: {e}")
    
    def detect_and_predict(self, frame):
        """Detect faces and predict emotions"""
        faces = []
        emotions = []
        confidences = []
        
        # Face detection based on detector type
        if self.use_yunet:
            # YuNet detector (faster)
            height, width, _ = frame.shape
            self.face_detector.setInputSize((width, height))
            _, face_detections = self.face_detector.detect(frame)
            
            if face_detections is not None:
                for detection in face_detections:
                    box = detection[0:4].astype(np.int32)
                    x, y, w, h = box[0], box[1], box[2] - box[0], box[3] - box[1]
                    if w > 0 and h > 0:
                        faces.append((x, y, w, h))
                        face_roi = frame[y:y+h, x:x+w]
                        emotion, confidence = self.predict_emotion(face_roi)
                        emotions.append(emotion)
                        confidences.append(confidence)
        else:
            # Haar cascade detector
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_rects = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            for (x, y, w, h) in face_rects:
                faces.append((x, y, w, h))
                face_roi = frame[y:y+h, x:x+w]
                emotion, confidence = self.predict_emotion(face_roi)
                emotions.append(emotion)
                confidences.append(confidence)
        
        # Update last faces if we found any
        if faces:
            self.last_faces = list(zip(faces, emotions, confidences))
            self.last_face_time = time.time()
            
        return faces, emotions, confidences
    
    def predict_emotion(self, face_img):
        """Predict emotion using appropriate model"""
        if self.model_type == 'tflite':
            return self.predict_emotion_tflite(face_img)
        else:
            return self.predict_emotion_keras(face_img)
    
    def predict_emotion_keras(self, face_img):
        """Predict emotion using Keras model"""
        try:
            # Resize and preprocess
            face_input = cv2.resize(face_img, (224, 224))
            face_input = cv2.cvtColor(face_input, cv2.COLOR_BGR2RGB)
            face_input = np.expand_dims(face_input, axis=0) / 255.0
            
            # Predict
            preds = self.model.predict(face_input, verbose=0)
            emotion_idx = np.argmax(preds)
            emotion = self.emotions[emotion_idx]
            confidence = float(preds[0][emotion_idx]) * 100
            
            return emotion, confidence
        except Exception as e:
            print(f"Keras prediction error: {e}")
            return "Unknown", 0
    
    def predict_emotion_tflite(self, face_img):
        """Predict emotion using TFLite model"""
        try:
            # Resize and preprocess based on model input shape
            face_input = cv2.resize(face_img, (self.input_shape[1], self.input_shape[0]))
            face_input = cv2.cvtColor(face_input, cv2.COLOR_BGR2RGB)
            face_input = np.expand_dims(face_input, axis=0).astype(np.float32) / 255.0
            
            # Set input tensor
            self.interpreter.set_tensor(self.input_details[0]['index'], face_input)
            
            # Run inference
            self.interpreter.invoke()
            
            # Get output
            preds = self.interpreter.get_tensor(self.output_details[0]['index'])
            
            # Process results
            emotion_idx = np.argmax(preds)
            emotion = self.emotions[emotion_idx]
            confidence = float(preds[0][emotion_idx]) * 100
            
            return emotion, confidence
        except Exception as e:
            print(f"TFLite prediction error: {e}")
            return "Unknown", 0
    
    def start_webcam(self):
        """Start webcam with high-performance settings"""
        # Try different backend options
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        
        for backend in backends:
            try:
                self.cap = cv2.VideoCapture(0, backend)
                if self.cap.isOpened():
                    break
            except:
                continue
        
        if not self.cap.isOpened():
            print("Error: Could not open webcam with any backend.")
            sys.exit(1)
        
        # Set camera properties for performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)  # Buffer size for smoother capture
        
        print(f"Webcam started: {self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)} @ {self.cap.get(cv2.CAP_PROP_FPS)} FPS")
    
    def run(self):
        """Run real-time emotion detection with threading"""
        self.start_webcam()
        
        # Start prediction thread
        self.start_prediction_thread()
        
        window_name = "Emotion Detection (High Performance)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        self.running = True
        frame_id = 0
        
        # For FPS calculation
        fps_start_time = time.time()
        fps_frame_count = 0
        
        # Memory check interval
        last_memory_check = time.time()
        memory_check_interval = 2.0  # seconds
        
        try:
            while self.running:
                # Capture frame-by-frame
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Failed to read frame")
                    continue
                
                # Submit frame for processing if queue not full
                if not self.frame_queue.full():
                    self.frame_queue.put((frame_id, frame.copy()))
                
                # Check if we have results to display
                result_available = False
                if not self.result_queue.empty():
                    result_frame_id, faces, emotions, confidences, processing_time = self.result_queue.get()
                    result_available = True
                    
                    # Draw face detections and emotions
                    frame = self.draw_detections(frame, faces, emotions, confidences)
                
                # If no current results, check if we have recent faces to display
                if not result_available:
                    current_time = time.time()
                    if current_time - self.last_face_time < self.face_timeout and self.last_faces:
                        # Use the last detected faces for smoother display
                        for (face, emotion, confidence) in self.last_faces:
                            x, y, w, h = face
                            self.draw_face_box(frame, x, y, w, h, emotion, confidence)
                
                # Setiap 1 detik, program menghitung FPS dan mereset penghitung :
                fps_frame_count += 1
                if (time.time() - fps_start_time) > 1.0:  # Update FPS every second
                    self.fps = fps_frame_count / (time.time() - fps_start_time)
                    self.fps_values.append(self.fps)
                    fps_frame_count = 0
                    fps_start_time = time.time()
                
                # Add performance metrics overlay
                self.add_metrics_overlay(frame)
                
                # Display the frame
                cv2.imshow(window_name, frame)
                
                # Program mengecek penggunaan memori secara periodik (setiap 2 detik)
                current_time = time.time()
                if current_time - last_memory_check >= memory_check_interval:
                    self.memory_usage.append(self.get_memory_usage())
                    last_memory_check = current_time
                
                # Increment frame counter
                frame_id += 1
                
                # Exit on 'q' press
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q or ESC
                    self.running = False
                    break
                
                # Check if window is closed
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.running = False
                    break
                
        except Exception as e:
            print(f"Error in main loop: {e}")
        finally:
            # Clean up
            self.cleanup()
    
    def draw_detections(self, frame, faces, emotions, confidences):
        """Draw detected faces and emotions on the frame"""
        for i, (x, y, w, h) in enumerate(faces):
            if i < len(emotions) and i < len(confidences):
                self.draw_face_box(frame, x, y, w, h, emotions[i], confidences[i])
        return frame
    
    def draw_face_box(self, frame, x, y, w, h, emotion, confidence):
        """Draw a single face box with emotion label"""
        # Get color based on emotion
        colors = {
            'Angry': (0, 0, 255),    # Red
            'Happy': (0, 255, 0),    # Green
            'Neutral': (255, 255, 0), # Cyan
            'Sad': (255, 0, 0),      # Blue
            'Surprise': (0, 165, 255) # Orange
        }
        color = colors.get(emotion, (0, 255, 0))  # Default to green
        
        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Create label with emotion and confidence
        label = f"{emotion}: {confidence:.1f}%"
        
        # Calculate text size and position for better visibility
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_x = x
        text_y = y - 10 if y > 20 else y + h + 20
        
        # Draw background rectangle for text
        cv2.rectangle(frame, (text_x, text_y - text_size[1] - 5), 
                     (text_x + text_size[0], text_y + 5), color, -1)
        
        # Draw text
        cv2.putText(frame, label, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return frame
    
    def add_metrics_overlay(self, frame):
        """Add performance metrics overlay to the frame"""
        # Create darker semi-transparent overlay at the bottom
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-90), (250, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Add FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, h-65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 4. Untuk menampilkan waktu pemrosesan pada overlay:
        if self.frame_times:
            avg_time = sum(self.frame_times[-10:]) / min(len(self.frame_times), 10) * 1000  # ms
            cv2.putText(frame, f"Processing: {avg_time:.1f} ms", (10, h-40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Penggunaan memori saat ini ditampilkan pada frame:
        mem_usage = self.get_memory_usage()
        cv2.putText(frame, f"Memory: {mem_usage:.1f} MB", (10, h-15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def cleanup(self):
        """Clean up resources and show statistics"""
        print("\nShutting down and collecting performance data...")
        
        # Stop threads
        self.prediction_running = False
        if self.prediction_thread and self.prediction_thread.is_alive():
            self.prediction_thread.join(timeout=1.0)
        
        # Release webcam
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        
        # Close windows
        cv2.destroyAllWindows()
        
        # Display performance statistics
        self.display_performance_stats()
        
        # Save performance data
        self.save_performance_data()
    
    def display_performance_stats(self):
        """Display comprehensive performance statistics"""
        print("\n" + "="*60)
        print("PERFORMANCE STATISTICS")
        print("="*60)
        
        # Processing speed statistics
        if self.frame_times:
            avg_time = sum(self.frame_times) / len(self.frame_times) * 1000
            max_time = max(self.frame_times) * 1000
            min_time = min(self.frame_times) * 1000
            print(f"Processing Time:")
            print(f"  Average: {avg_time:.2f} ms per frame")
            print(f"  Minimum: {min_time:.2f} ms")
            print(f"  Maximum: {max_time:.2f} ms")
            print(f"  Theoretical max FPS: {1000/avg_time:.2f}")
        
        # FPS statistics
        if self.fps_values:
            avg_fps = sum(self.fps_values) / len(self.fps_values)
            max_fps = max(self.fps_values)
            # print(f"Actual FPS:")
            # print(f"  Average: {avg_fps:.2f}")
            # print(f"  Maximum: {max_fps:.2f}")
        
        # Memory usage
        if self.memory_usage:
            avg_memory = sum(self.memory_usage) / len(self.memory_usage)
            max_memory = max(self.memory_usage)
            memory_growth = max_memory - self.initial_memory
            print(f"Memory Usage:")
            print(f"  Initial: {self.initial_memory:.2f} MB")
            print(f"  Average: {avg_memory:.2f} MB")
            print(f"  Maximum: {max_memory:.2f} MB")
            print(f"  Growth: {memory_growth:.2f} MB")
        
        print("="*60)
    
    def save_performance_data(self):
        """Save performance data to CSV file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = os.path.basename(self.model_path).split('.')[0]
        filename = f"performance_{model_name}_{timestamp}.csv"
        
        try:
            with open(filename, 'w') as f:
                f.write("frame,processing_time_ms,fps,memory_mb\n")
                for i in range(min(len(self.frame_times), len(self.fps_values), len(self.memory_usage))):
                    f.write(f"{i},{self.frame_times[i]*1000:.2f},{self.fps_values[i]:.2f},{self.memory_usage[i]:.2f}\n")
            
            print(f"Performance data saved to {filename}")
        except Exception as e:
            print(f"Error saving performance data: {e}")


if __name__ == "__main__":
    # Default paths
    MODEL_PATH = "./final_model/vgg16_lasso_pruned_finetuned_final.keras"
    CASCADE_PATH = "haarcascade_frontalface_default.xml"
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        MODEL_PATH = sys.argv[1]
    
    print(f"Using model: {MODEL_PATH}")
    
    # Create and run detector
    detector = EmotionDetector(MODEL_PATH, CASCADE_PATH)
    detector.run()