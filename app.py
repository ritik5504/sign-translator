import os
import argparse
import time
import textwrap
import logging
import warnings


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


imported_modules = []

 
try:
    import cv2
    imported_modules.append("OpenCV")
except ImportError:
    logger.error("Failed to import OpenCV (cv2). Please install with: pip install opencv-python")
    cv2 = None

try:
    import numpy as np
    imported_modules.append("NumPy")
except ImportError:
    logger.error("Failed to import NumPy. Please install with: pip install numpy")
    np = None

try:
    import tensorflow as tf

    tf.get_logger().setLevel(logging.ERROR)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  
    warnings.filterwarnings('ignore', category=FutureWarning) 
    imported_modules.append("TensorFlow")
except ImportError:
    logger.error("Failed to import TensorFlow. Please install with: pip install tensorflow")
    tf = None

try:
    import mediapipe as mp
    imported_modules.append("MediaPipe")
except ImportError:
    logger.error("Failed to import MediaPipe. Please install with: pip install mediapipe")
    mp = None

try:
    from flask import Flask, Response, render_template, jsonify, url_for, redirect
    imported_modules.append("Flask")
except ImportError:
    logger.error("Failed to import Flask. Please install with: pip install flask")
    Flask, Response, render_template, jsonify = None, None, None, None


try:
    from text_to_speech import TextToSpeech
    imported_modules.append("TextToSpeech")
except ImportError:
    logger.warning("TextToSpeech module not found. Creating fallback...")
    
    class TextToSpeech:
        def __init__(self):
            self.available = False
            logger.warning("Using fallback Text-to-Speech. Install the proper module for full functionality.")
            
        def speak(self, text):
            logger.info(f"TTS would say: {text}")
            return False


if mp:
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    try:
        hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.9)
    except Exception as e:
        logger.error(f"Failed to initialize MediaPipe Hands: {e}")
        hands = None
else:
    mp_hands, mp_drawing, hands = None, None, None


if Flask:
    app = Flask(__name__, static_folder='static')
    

    @app.errorhandler(404)
    def page_not_found(e):
        return render_template('error.html', error_code=404, error_message="Page not found"), 404
    
    @app.errorhandler(500)
    def server_error(e):
        return render_template('error.html', error_code=500, error_message="Internal server error"), 500
else:
    app = None


current_sentence = ""
last_prediction = ""
prediction_start_time = 0
prediction_duration = 2
special_commands = ["ADD", "SPACE", "DELETE", "NOTHING"]
tts = TextToSpeech()


def load_model():
    """Load the trained model with error handling"""
    if not tf:
        logger.error("TensorFlow not available. Model cannot be loaded.")
        return None
        
    try:
        if os.path.exists('sign_language_model.h5'):
            model = tf.keras.models.load_model('sign_language_model.h5')
            logger.info("Model loaded successfully")
            return model
        else:
            logger.warning("Model file 'sign_language_model.h5' not found")
            return None
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None


def get_prediction_text(index):
    if index < 26:
        return chr(index + 65) 
    elif index == 26:
        return "ADD"
    elif index == 27:
        return "SPACE"
    elif index == 28:
        return "DELETE"
    elif index == 29:
        return "NOTHING"
    return "UNKNOWN"


def process_frame(frame, model=None):
    global current_sentence, last_prediction, prediction_start_time
    
    if frame is None or cv2 is None:
        logger.error("Frame processing failed: OpenCV not available or frame is None")
        
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        if cv2:
            cv2.putText(blank_frame, "Video processing error", (50, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        return blank_frame
        
    try:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        
        if hands is None:
            cv2.putText(frame, "MediaPipe Hands not available", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            return frame
            
        results = hands.process(frame_rgb)

        prediction = ""
        confidence = 0
        current_time = time.time()

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
             
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

               
                h, w, _ = frame.shape
                x_min, y_min = w, h
                x_max, y_max = 0, 0

                for landmark in hand_landmarks.landmark:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    x_min = min(x_min, x)
                    y_min = min(y_min, y)
                    x_max = max(x_max, x)
                    y_max = max(y_max, y)
 
              
                padding = 20
                x_min = max(0, x_min - padding)
                y_min = max(0, y_min - padding)
                x_max = min(w, x_max + padding)
                y_max = min(h, y_max + padding)

                
                roi = frame[y_min:y_max, x_min:x_max]

                
                if roi.size > 0:  
      
                    landmarks_list = []
                    for landmark in hand_landmarks.landmark:
                        landmarks_list.append([landmark.x, landmark.y, landmark.z])

                    
                    landmarks_array = np.array(landmarks_list).flatten()  
                    landmarks_input = np.expand_dims(landmarks_array, axis=0) 

                   
                    if model is not None:
                        try:
                            prediction_result = model.predict(landmarks_input, verbose=0)
                            predicted_class = np.argmax(prediction_result[0])
                            confidence = prediction_result[0][predicted_class] * 100
                            prediction = get_prediction_text(predicted_class)
                        except Exception as e:
                            logger.error(f"Prediction error: {e}")
                            prediction = ""
                            confidence = 0

               
                if prediction == last_prediction:
                    if current_time - prediction_start_time >= prediction_duration:
                        if prediction == "ADD":
                            pass
                        elif prediction == "SPACE":
                            current_sentence += " "
                            prediction_start_time = current_time
                        elif prediction == "DELETE":
                            if current_sentence:
                                current_sentence = current_sentence[:-1]
                            prediction_start_time = current_time
                        elif prediction == "NOTHING":
                            pass
                        elif prediction_start_time > 0:
                            current_sentence += prediction
                            prediction_start_time = current_time
                else:
                    last_prediction = prediction
                    prediction_start_time = current_time
        else:
            last_prediction = ""
            prediction_start_time = 0

        
        if prediction:
            # Show which letter/command is currently being processed on-screen.
            # Use a clear label and include confidence when available.
            if prediction:
                text = f"Processing: {prediction}"
                try:
                    if confidence and confidence > 0:
                        text += f" ({confidence:.0f}%)"
                except Exception:
                    pass

            remaining_time = max(0, prediction_duration - (current_time - prediction_start_time))

            # Draw background box and label
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.rectangle(frame, (10, 25), (10 + text_size[0] + 10, 50), (0, 0, 0), -1)
            cv2.putText(frame, text, (15, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 170), 2, cv2.LINE_AA)

            # Progress bar for how long the prediction has been held
            progress = min(1.0, (current_time - prediction_start_time) / prediction_duration)
            bar_width = int(progress * 180)

            cv2.rectangle(frame, (10, 55), (190, 70), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, 55), (10 + bar_width, 70), (0, 255, 170), -1)

            # Remaining time display
            time_text = f"{remaining_time:.1f}s"
            time_size = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (195, 55), (195 + time_size[0] + 6, 70), (0, 0, 0), -1)
            cv2.putText(frame, time_text, (198, 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 170), 2, cv2.LINE_AA)
        else:
            
            text = "No hand detected"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.rectangle(frame, (10, 25), (10 + text_size[0] + 10, 50), (0, 0, 0), -1)
            cv2.putText(frame, text, (15, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2, cv2.LINE_AA)

       
        sentence_label = "Sentence:"
        label_size = cv2.getTextSize(sentence_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (10, 80), (10 + label_size[0] + 10, 105), (0, 0, 0), -1)
        cv2.putText(frame, sentence_label, (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA) 
        


        sentence_lines = textwrap.wrap(current_sentence, width=40)
        for i, line in enumerate(sentence_lines):
            y_pos = 130 + i*25 
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (10, y_pos - 20), (10 + text_size[0] + 10, y_pos + 5), (0, 0, 0), -1)
            cv2.putText(frame, line, (15, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        return frame
        
    except Exception as e:
        logger.error(f"Error processing frame: {e}")
        
        cv2.putText(frame, f"Processing error: {str(e)[:30]}...", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        return frame


def generate_frames():
    """Generate video frames with robust error handling"""
    if cv2 is None:
        logger.error("Cannot generate frames: OpenCV not available")
        while True:
            
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            if np is None:  
                frame_bytes = b''
            else:
                cv2.putText(blank_frame, "OpenCV not available", (180, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                _, buffer = cv2.imencode('.jpg', blank_frame)
                frame_bytes = buffer.tobytes()
                
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(1)  
        return
    
    try:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            logger.error("Failed to open camera")
            camera_available = False
        else:
            camera_available = True
            
           
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1500)
                
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            logger.info("Camera initialized at higher resolution")
            
        model = load_model()

        while True:
            if not camera_available:
               
                blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)  
                text = "Camera not available"
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                text_x = (blank_frame.shape[1] - text_size[0]) // 2
                text_y = (blank_frame.shape[0] + text_size[1]) // 2
                cv2.putText(blank_frame, text, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                processed_frame = blank_frame
            else:
                success, frame = camera.read()
                if not success:
                    logger.error("Failed to read frame from camera")
                    blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)  
                    text = "Camera read error"
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                    text_x = (blank_frame.shape[1] - text_size[0]) // 2
                    text_y = (blank_frame.shape[0] + text_size[1]) // 2
                    cv2.putText(blank_frame, text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                    processed_frame = blank_frame
                else:
                    
                    processed_frame = process_frame(frame, model)

            try:
                ret, buffer = cv2.imencode('.jpg', processed_frame)
                frame_bytes = buffer.tobytes()
            except Exception as e:
                logger.error(f"Error encoding frame: {e}")
                # Fallback to blank frame with better visibility
                blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                text = "Frame encoding error"
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                text_x = (blank_frame.shape[1] - text_size[0]) // 2
                text_y = (blank_frame.shape[0] + text_size[1]) // 2
                cv2.putText(blank_frame, text, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                ret, buffer = cv2.imencode('.jpg', blank_frame)
                frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
 
    except Exception as e: 
        logger.error(f"Error in frame generation: {e}")
       
        while True:
            blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            text = f"Error: {str(e)[:50]}..."
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = (blank_frame.shape[1] - text_size[0]) // 2
            text_y = (blank_frame.shape[0] + text_size[1]) // 2
            cv2.putText(blank_frame, text, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            ret, buffer = cv2.imencode('.jpg', blank_frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(1)  
    finally:
        if 'camera' in locals() and camera_available:
            camera.release()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_sentence')
def get_sentence():
    global current_sentence
    return jsonify({'sentence': current_sentence})



@app.route('/api/reset_sentence')  
def reset_sentence():
    global current_sentence


    current_sentence = ""  
    return jsonify({'result': 'success'})

@app.route('/speak_sentence')
def speak_sentence():
    global current_sentence
    if current_sentence:
        tts.speak(current_sentence)
        return jsonify({'result': 'success', 'sentence': current_sentence})
    return jsonify({'result': 'error', 'message': 'No sentence to speak'})


def collect_training_data():
    print("Starting data collection for sign language training...")
    print("Including special commands: ADD, SPACE, DELETE, NOTHING")
    print("Press 's' to skip to next sign or wait for automatic collection")
    print("Press 'q' to quit")

    camera = cv2.VideoCapture(0)


    os.makedirs('dataset', exist_ok=True)

  
    for alphabet in range(65, 91): 
        os.makedirs(f'dataset/{chr(alphabet)}', exist_ok=True)


    for command in special_commands:
        os.makedirs(f'dataset/{command}', exist_ok=True)

 
    all_signs = [chr(i) for i in range(65, 91)] + special_commands
    current_index = 0
    current_sign = all_signs[current_index]

    sample_count = 0
    max_samples = 100
    delay_counter = 0

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
        while True:
            success, frame = camera.read()
            if not success:
                break

          
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            
            if current_sign in special_commands:
                instruction = ""
                if current_sign == "ADD":
                    instruction = "Show a thumbs up gesture to add the letter"
                elif current_sign == "SPACE":
                    instruction = "Show an open palm facing forward for space"
                elif current_sign == "DELETE":
                    instruction = "Show an index finger swipe for delete"
                elif current_sign == "NOTHING":
                    instruction = "Show a closed fist for no action"

              
                lines = textwrap.wrap(instruction, width=40)
                for i, line in enumerate(lines):
                    cv2.putText(frame, line, (10, 200 + i*30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                 
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                   
                    if sample_count < max_samples and delay_counter % 3 == 0:
                        landmarks = []
                        for landmark in hand_landmarks.landmark:
                            landmarks.append([landmark.x, landmark.y, landmark.z])

                      
                        np.save(f'dataset/{current_sign}/{current_sign}_{sample_count}.npy', landmarks)
                        sample_count += 1

                    delay_counter += 1

            
            progress = sample_count / max_samples * 100
            bar_width = int(progress / 2)
            progress_bar = '[' + '=' * bar_width + ' ' * (50 - bar_width) + ']'

            cv2.putText(frame, f"Sign: {current_sign} ({sample_count}/{max_samples})",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, progress_bar,
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

         
            cv2.imshow('Data Collection', frame)

    
            key = cv2.waitKey(1) & 0xFF

           
            if key == ord('q'):
                break

            if key == ord('s') or sample_count >= max_samples:
                current_index = (current_index + 1) % len(all_signs)
                current_sign = all_signs[current_index]
                sample_count = 0
                print(f"Moving to sign {current_sign}")

               
                if current_index == 0:
                    print("Data collection complete!")
                    break

    camera.release()
    cv2.destroyAllWindows()
    print("Dataset collection finished. Now you can train the model.")

def create_html_template():
    """Create HTML templates for the web application with a premium design"""
    logger.info("Creating HTML templates")
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    
   
    with open('static/css/style.css', 'w') as f:
        f.write('''
:root {
    --primary-color: #4361ee;
    --secondary-color: #3f37c9;
    --accent-color: #4895ef;
    --background-color: #f8f9fa;
    --card-color: #ffffff;
    --text-color: #333333;
    --border-color: #e0e0e0;
    --success-color: #4cc9f0;
    --delete-color: #f72585;
    --shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    --transition: all 0.3s ease;
}

body {
    font-family: 'Poppins', sans-serif;
    margin: 0;
    padding: 0;
    background-color: var(--background-color);
    color: var(--text-color);
    line-height: 1.6;
}

.header {
    background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
    color: white;
    padding: 2rem 0;
    margin-bottom: 2rem;
    box-shadow: var(--shadow);
}

h1 {
    margin: 0;
    font-weight: 600;
    font-size: 2.5rem;
}

h3 {
    font-weight: 500;
    color: var(--secondary-color);
    margin-top: 2rem;
    position: relative;
    display: inline-block;
}

h3::after {
    content: '';
    display: block;
    width: 50px;
    height: 3px;
    background-color: var(--accent-color);
    margin: 8px auto 0;
}

p {
    color: #666;
    margin-bottom: 1.5rem;
}

.container {
    max-width: 1000px;
    margin: 0 auto;
    padding: 0 20px;
}

.card {
    background-color: var(--card-color);
    border-radius: 12px;
    box-shadow: var(--shadow);
    padding: 25px;
    margin-bottom: 2rem;
    transition: var(--transition);
}

.card:hover {
    box-shadow: 0 10px 20px rgba(0, 0, 0, 0.12);
}

.video-container {
    position: relative;
    margin: 2rem auto;
    max-width: 640px;
}

.video-feed {
    width: 100%;
    height: auto;
    border-radius: 10px;
    border: none;
    box-shadow: var(--shadow);
    transition: var(--transition);
    overflow: hidden;
}

.video-overlay {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(0, 0, 0, 0.1);
    border-radius: 10px;
    pointer-events: none;
}

.sentence-display {
    background-color: var(--background-color);
    border-left: 4px solid var(--accent-color);
    padding: 20px;
    border-radius: 6px;
    font-size: 1.5rem;
    min-height: 80px;
    margin: 2rem 0;
    text-align: left;
    transition: var(--transition);
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.05);
}

.control-buttons {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 15px;
    margin: 1.5rem 0;
}

.btn {
    background-color: var(--primary-color);
    color: white;
    border: none;
    padding: 12px 24px;
    border-radius: 50px;
    cursor: pointer;
    font-size: 1rem;
    font-weight: 500;
    transition: var(--transition);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
}

.btn:hover {
    background-color: var(--secondary-color);
    transform: translateY(-2px);
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
}

.btn:active {
    transform: translateY(0);
}

.btn-clear {
    background-color: var(--delete-color);
}

.btn-speak {
    background-color: var(--success-color);
}

.alphabet-guide {
    display: grid;    
    grid-template-columns: repeat(auto-fill, minmax(60px, 1fr));
    gap: 12px;
    margin: 1.5rem 0;
}

.alphabet-item {
    background-color: var(--card-color);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 15px 0;
    aspect-ratio: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    font-size: 1.25rem;
    position: relative;
    cursor: pointer;
    transition: var(--transition);
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
}

.alphabet-item:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 15px rgba(0, 0, 0, 0.1);
    background-color: var(--primary-color);
    color: white;
    border-color: var(--primary-color);
}

.alphabet-item .hover-sign {
    display: none;
    position: absolute;
    bottom: 115%;
    left: 50%;
    transform: translateX(-50%);
    z-index: 10;
    width: 150px;
    height: auto;
    box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2);
    border-radius: 8px;
    border: 3px solid white;
}

.alphabet-item:hover .hover-sign {
    display: block;
}

.command-guide {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 15px;
    margin: 1.5rem 0;
}

.command-item {
    background: linear-gradient(135deg, var(--primary-color), var(--accent-color));
    color: white;
    border-radius: 8px;
    padding: 12px 20px;
    min-width: 100px;
    text-align: center;
    font-weight: 500;
    transition: var(--transition);
    box-shadow: var(--shadow);
}

.command-item:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 15px rgba(0, 0, 0, 0.1);
}

.theme-toggle {
    background: linear-gradient(135deg, #6c757d, #495057);
    color: white;
    border-radius: 50px;
    padding: 12px 24px;
    min-width: 180px;
    text-align: center;
    font-weight: 500;
    margin-top: 1.5rem;
    cursor: pointer;
    transition: var(--transition);
    border: none;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin: 2rem auto;
    box-shadow: var(--shadow);
}

.theme-toggle:hover {
    background: linear-gradient(135deg, #495057, #343a40);
    transform: translateY(-2px);
    box-shadow: 0 8px 15px rgba(0, 0, 0, 0.1);
}

.loading {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 70px;
    height: 70px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.loading::after {
    content: '';
    width: 50px;
    height: 50px;
    border: 5px solid var(--background-color);
    border-top-color: var(--primary-color);
    border-radius: 50%;
    animation: loading 1s ease infinite;
}

@keyframes loading {
    to {
        transform: rotate(360deg);
    }
}

.dark-mode {
    --background-color: #121212;
    --card-color: #1e1e1e;
    --text-color: #e0e0e0;
    --border-color: #333333;
    --shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
}

.dark-mode .header {
    background: linear-gradient(135deg, #2b2d42, #1d3557);
}

.dark-mode h3 {
    color: var(--accent-color);
}

.dark-mode p {
    color: #aaa;
}

.dark-mode .alphabet-item {
    background-color: #2a2a2a;
    border-color: #444;
    color: #eee;
}

.dark-mode .alphabet-item:hover {
    background-color: var(--primary-color);
    border-color: var(--primary-color);
}

.dark-mode .sentence-display {
    background-color: #2a2a2a;
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.2);
}

.footer {
    text-align: center;
    padding: 2rem 0;
    margin-top: 3rem;
    color: #666;
    font-size: 0.9rem;
}

.footer a {
    color: var(--primary-color);
    text-decoration: none;
}

.error-container {
    text-align: center;
    padding: 5rem 1rem;
}

.error-code {
    font-size: 8rem;
    font-weight: 700;
    color: var(--primary-color);
    margin: 0;
    line-height: 1;
}

.error-message {
    font-size: 2rem;
    margin: 1rem 0 2rem;
}

.status-badge {
    display: inline-block;
    padding: 0.35em 0.65em;
    font-size: 0.75em;
    font-weight: 700;
    line-height: 1;
    text-align: center;
    white-space: nowrap;
    vertical-align: baseline;
    border-radius: 0.25rem;
    margin-left: 10px;
}

.status-badge-success {
    color: #fff;
    background-color: var(--success-color);
}

.status-badge-warning {
    color: #212529;
    background-color: #ffc107;
}

.status-badge-danger {
    color: #fff;
    background-color: var(--delete-color);
}

@media (max-width: 768px) {
    .container {
        padding: 0 15px;
    }
    
    h1 {
        font-size: 2rem;
    }
    
    .sentence-display {
        font-size: 1.2rem;
        min-height: 60px;
    }
    
    .alphabet-guide {
        grid-template-columns: repeat(auto-fill, minmax(50px, 1fr));
    }
    
    .alphabet-item {
        padding: 10px 0;
        font-size: 1rem;
    }
    
    .command-item {
        min-width: 80px;
        padding: 10px 15px;
    }
}
        ''')
    
    # Create JavaScript file
    with open('static/js/app.js', 'w') as f:
        f.write('''
// Update sentence from the server
function updateSentence() {
    fetch('/get_sentence')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            document.getElementById('sentence-display').innerText = data.sentence || "Your translated text will appear here...";
        })
        .catch(error => {
            console.error('Error fetching sentence:', error);
        });
}

// Reset the current sentence
function resetSentence() {
    const button = document.getElementById('clear-button');
    const originalText = button.innerHTML;
    
    button.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Clearing...';
    button.disabled = true;
    
    fetch('/api/reset_sentence')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            updateSentence();
            setTimeout(() => {
                button.innerHTML = originalText;
                button.disabled = false;
            }, 500);
        })
        .catch(error => {
            console.error('Error resetting sentence:', error);
            button.innerHTML = originalText;
            button.disabled = false;
        });
}

// Speak the current sentence
function speakSentence() {
    const button = document.getElementById('speak-button');
    const originalText = button.innerHTML;
    
    button.innerHTML = '<i class="fas fa-volume-up"></i> Speaking...';
    button.disabled = true;
    
    fetch('/speak_sentence')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            if (data.result === 'success') {
                console.log('Speaking: ' + data.sentence);
                setTimeout(() => {
                    button.innerHTML = originalText;
                    button.disabled = false;
                }, 2000);
            } else {
                console.error('Error speaking sentence:', data.message);
                button.innerHTML = originalText;
                button.disabled = false;
                
                // Show error toast
                showToast(data.message || 'Error speaking sentence', 'error');
            }
        })
        .catch(error => {
            console.error('Error speaking sentence:', error);
            button.innerHTML = originalText;
            button.disabled = false;
        });
}

// Toggle dark mode
function toggleDarkMode() {
    document.body.classList.toggle('dark-mode');
    const button = document.getElementById('theme-toggle');
    
    if (document.body.classList.contains('dark-mode')) {
        button.innerHTML = '<i class="fas fa-sun"></i> Light Mode';
        localStorage.setItem('darkMode', 'enabled');
    } else {
        button.innerHTML = '<i class="fas fa-moon"></i> Dark Mode';
        localStorage.setItem('darkMode', 'disabled');
    }
}

// Show toast notification
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = message;
    
    document.body.appendChild(toast);
    
    setTimeout(() => {
        toast.classList.add('show');
    }, 10);
    
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => {
            document.body.removeChild(toast);
        }, 300);
    }, 3000);
}

// Update system status indicators
function updateSystemStatus() {
    fetch('/system_status')
        .then(response => response.json())
        .then(data => {
            const statusContainer = document.getElementById('system-status');
            if (!statusContainer) return;
            
            statusContainer.innerHTML = '';
            
            for (const [module, status] of Object.entries(data.modules)) {
                const statusClass = status ? 'status-badge-success' : 'status-badge-danger';
                const statusText = status ? 'Available' : 'Unavailable';
                
                const badge = document.createElement('div');
                badge.className = 'system-status-item';
                badge.innerHTML = `
                    ${module} <span class="status-badge ${statusClass}">${statusText}</span>
                `;
                
                statusContainer.appendChild(badge);
            }
        })
        .catch(error => {
            console.error('Error updating system status:', error);
        });
}

// Initialize when the page loads
document.addEventListener('DOMContentLoaded', () => {
    // Set up interval to update sentence
    setInterval(updateSentence, 1000);
    
    // Check for saved theme preference
    if (localStorage.getItem('darkMode') === 'enabled') {
        document.body.classList.add('dark-mode');
        const themeToggle = document.getElementById('theme-toggle');
        if (themeToggle) {
            themeToggle.innerHTML = '<i class="fas fa-sun"></i> Light Mode';
        }
    }
    
    // Hide loading animation when video loads
    const videoImg = document.getElementById('video-feed');
    if (videoImg) {
        videoImg.onload = function() {
            const loadingElement = document.getElementById('loading');
            if (loadingElement) {
                loadingElement.style.display = 'none';
            }
        };
    }
    
    // Update system status if needed
    if (document.getElementById('system-status')) {
        updateSystemStatus();
        setInterval(updateSystemStatus, 30000); // Update every 30 seconds
    }
});
        ''')
    
    # Create main index.html template
    with open('templates/index.html', 'w') as f:
        f.write('''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sign Language Translator</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <div class="header">
        <div class="container">
            <h1>Real-time Sign Language Translator</h1>
            <p>Hold hand signs for 2 seconds to add to your sentence</p>
        </div>
    </div>

    <div class="container">
        <div class="card">
            <div class="video-container">
                <img id="video-feed" class="video-feed" src="{{ url_for('video_feed') }}" alt="Video Feed">
                <div class="video-overlay"></div>
                <div id="loading" class="loading"></div>
            </div>

            <div class="sentence-display" id="sentence-display">Your translated text will appear here...</div>

            <div class="control-buttons">
                <button id="clear-button" class="btn btn-clear" onclick="resetSentence()">
                    <i class="fas fa-trash-alt"></i> Clear Sentence
                </button>
                <button id="speak-button" class="btn btn-speak" onclick="speakSentence()">
                    <i class="fas fa-volume-up"></i> Speak Sentence
                </button>
            </div>
        </div>

        <div class="card">
            <h3>American Sign Language Alphabet</h3>
            <div class="alphabet-guide">
                <div class="alphabet-item">A
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/A.jpg') }}" alt="A Sign Language">
                </div>
                <div class="alphabet-item">B
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/B.jpg') }}" alt="B Sign Language">
                </div>
                <div class="alphabet-item">C
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/C.jpg') }}" alt="C Sign Language">
                </div>
                <div class="alphabet-item">D
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/D.jpg') }}" alt="D Sign Language">
                </div>
                <div class="alphabet-item">E
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/E.jpg') }}" alt="E Sign Language">
                </div>
                <div class="alphabet-item">F
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/F.jpg') }}" alt="F Sign Language">
                </div>
                <div class="alphabet-item">G
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/G.jpg') }}" alt="G Sign Language">
                </div>
                <div class="alphabet-item">H
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/H.jpg') }}" alt="H Sign Language">
                </div>
                <div class="alphabet-item">I
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/I.jpg') }}" alt="I Sign Language">
                </div>
                <div class="alphabet-item">J
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/J.jpg') }}" alt="J Sign Language">
                </div>
                <div class="alphabet-item">K
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/K.jpg') }}" alt="K Sign Language">
                </div>
                <div class="alphabet-item">L
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/L.jpg') }}" alt="L Sign Language">
                </div>
                <div class="alphabet-item">M
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/M.jpg') }}" alt="M Sign Language">
                </div>
                <div class="alphabet-item">N
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/N.jpg') }}" alt="N Sign Language">
                </div>
                <div class="alphabet-item">O
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/O.jpg') }}" alt="O Sign Language">
                </div>
                <div class="alphabet-item">P
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/P.jpg') }}" alt="P Sign Language">
                </div>
                <div class="alphabet-item">Q
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/Q.jpg') }}" alt="Q Sign Language">
                </div>
                <div class="alphabet-item">R
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/R.jpg') }}" alt="R Sign Language">
                </div>
                <div class="alphabet-item">S
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/S.jpg') }}" alt="S Sign Language">
                </div>
                <div class="alphabet-item">T
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/T.jpg') }}" alt="T Sign Language">
                </div>
                <div class="alphabet-item">U
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/U.jpg') }}" alt="U Sign Language">
                </div>
                <div class="alphabet-item">V
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/V.jpg') }}" alt="V Sign Language">
                </div>
                <div class="alphabet-item">W
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/W.jpg') }}" alt="W Sign Language">
                </div>
                <div class="alphabet-item">X
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/X.jpg') }}" alt="X Sign Language">
                </div>
                <div class="alphabet-item">Y
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/Y.jpg') }}" alt="Y Sign Language">
                </div>
                <div class="alphabet-item">Z
                    <img class="hover-sign" src="{{ url_for('static', filename='Sign/Z.jpg') }}" alt="Z Sign Language">
                </div>
            </div>

            <h3>Special Commands</h3>
            <div class="command-guide">
                <div class="command-item">ADD</div>
                <div class="command-item">SPACE</div>
                <div class="command-item">DELETE</div>
                <div class="command-item">NOTHING</div>
            </div>
            
            <button id="theme-toggle" class="theme-toggle" onclick="toggleDarkMode()">
                <i class="fas fa-moon"></i> Dark Mode
            </button>
        </div>
    </div>

    <div class="footer">
        <div class="container">
            <p>Sign Language Translator &copy; 2023 | An AI-powered application for real-time sign language translation</p>
        </div>
    </div>

    <script src="{{ url_for('static', filename='js/app.js') }}"></script>
</body>
</html>''')
    
    # Create error.html template
    with open('templates/error.html', 'w') as f:
        f.write('''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Error - Sign Language Translator</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <div class="header">
        <div class="container">
            <h1>Sign Language Translator</h1>
        </div>
    </div>

    <div class="container">
        <div class="card error-container">
            <h1 class="error-code">{{ error_code }}</h1>
            <h2 class="error-message">{{ error_message }}</h2>
            <a href="/" class="btn">
                <i class="fas fa-home"></i> Back to Home
            </a>
        </div>
    </div>

    <div class="footer">
        <div class="container">
            <p>Sign Language Translator &copy; 2023 | An AI-powered application for real-time sign language translation</p>
        </div>
    </div>
</body>
</html>''')
    
    logger.info("HTML templates created successfully")

# Add a new system status route to check all components
@app.route('/system_status')
def system_status():
    """Return the status of all system components"""
    model_available = os.path.exists('sign_language_model.h5')
    
    status = {
        "modules": {
            "OpenCV": cv2 is not None,
            "TensorFlow": tf is not None,
            "MediaPipe": mp is not None,
            "NumPy": np is not None,
            "Flask": Flask is not None,
            "Model": model_available,
            "Text-to-Speech": getattr(tts, 'available', True)
        }
    }
    
    return jsonify(status)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sign Language Translator")
    parser.add_argument('--collect', action='store_true', help="Collect training data")
    parser.add_argument('--run', action='store_true', help="Run the web app")

    args = parser.parse_args()
    
    # Check and report any missing critical modules
    critical_missing = []
    if cv2 is None:
        critical_missing.append("OpenCV")
    if np is None:
        critical_missing.append("NumPy")
    if Flask is None:
        critical_missing.append("Flask")
        
    if critical_missing:
        logger.error(f"Critical modules missing: {', '.join(critical_missing)}")
        logger.error("Install missing modules with: pip install " + " ".join(
            ["opencv-python" if mod == "OpenCV" else mod.lower() for mod in critical_missing]
        ))
        exit(1)
        
    # Print available modules
    logger.info(f"Available modules: {', '.join(imported_modules)}")

    if args.collect:
        if mp is None:
            logger.error("MediaPipe is required for data collection. Install with: pip install mediapipe")
            exit(1)
        collect_training_data()
    elif args.run:
        # Create templates directory and files
        create_html_template()

        # Check if model exists
        if not os.path.exists('sign_language_model.h5'):
            logger.warning("Model not found. Please train the model first.")
            logger.warning("Run: python train_model.py")
            
        # Check if static/Sign directory exists
        if not os.path.exists('static/Sign'):
            logger.warning("Sign images directory not found. Creating placeholder...")
            os.makedirs('static/Sign', exist_ok=True)
            
            # Create a simple placeholder image for each letter
            if cv2 is not None and np is not None:
                for letter in [chr(i) for i in range(65, 91)]:  # A-Z
                    img = np.ones((300, 300, 3), dtype=np.uint8) * 255  # Increased size for better display
                    cv2.putText(img, letter, (100, 180), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 0), 8)
                    cv2.imwrite(f'static/Sign/{letter}.jpg', img)
                    logger.info(f"Created placeholder image for letter {letter}")

        logger.info("Starting web application...")
        logger.info("Access at http://127.0.0.1:5000")
        app.run(debug=True)
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  1. Collect training data: python3 app.py --collect")
        print("  2. Train the model:       python train_model.py")
        print("  3. Run the application:   python app.py --run")









