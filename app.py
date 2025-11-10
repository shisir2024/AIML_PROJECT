from flask import Flask, render_template, request, redirect, url_for
import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

UPLOAD_FOLDER = 'static/uploads/'
MODEL_PATH = 'model/driver_behavior_mobilenet_v2_finetuned.h5'
IMG_SIZE = 224

# Create uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max file size

# Load the trained model
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

class_names = ['other_activities', 'safe_driving', 'talking_phone', 'texting_phone', 'turning']

def prepare_image(path):
    """Preprocess image for model prediction"""
    try:
        img = cv2.imread(path)
        if img is None:
            raise ValueError("Could not read image")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)
        return img
    except Exception as e:
        print(f"Error preparing image: {e}")
        return None

def get_behavior_description(class_name, confidence):
    """Get user-friendly behavior description"""
    descriptions = {
        'safe_driving': {
            'display_name': 'Safe Driving',
            'level': 'safe',
            'message': 'Driver appears to be focused and driving safely.'
        },
        'talking_phone': {
            'display_name': 'Talking on Phone',
            'level': 'warning', 
            'message': 'Driver is talking on phone. Please focus on the road.'
        },
        'texting_phone': {
            'display_name': 'Texting on Phone',
            'level': 'danger',
            'message': 'Critical: Driver is texting. This is highly dangerous!'
        },
        'turning': {
            'display_name': 'Turning Head',
            'level': 'warning',
            'message': 'Driver is turning head. May indicate distraction.'
        },
        'other_activities': {
            'display_name': 'Other Activities',
            'level': 'warning',
            'message': 'Unusual activity detected. Please focus on driving.'
        }
    }
    
    return descriptions.get(class_name, {
        'display_name': class_name.replace('_', ' ').title(),
        'level': 'warning',
        'message': 'Activity detected. Please maintain focus on driving.'
    })

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if model is loaded
        if model is None:
            return render_template('index.html', 
                                 filename=None,
                                 error="Model not loaded. Please check model file.")
        
        # Check if file was uploaded
        if 'file' not in request.files:
            return render_template('index.html', 
                                 filename=None,
                                 error="No file selected.")
        
        file = request.files['file']
        
        # Check if filename is empty
        if file.filename == '':
            return render_template('index.html', 
                                 filename=None,
                                 error="No file selected.")
        
        # Check if file is allowed
        if file and allowed_file(file.filename):
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Prepare and predict
                img = prepare_image(filepath)
                if img is None:
                    return render_template('index.html', 
                                         filename=None,
                                         error="Error processing image. Please try another file.")
                
                preds = model.predict(img)
                class_id = np.argmax(preds)
                confidence = round(preds[0][class_id] * 100, 2)
                result_class = class_names[class_id]
                
                # Get behavior info
                behavior_info = get_behavior_description(result_class, confidence)
                
                return render_template('index.html', 
                                     filename=filename, 
                                     result_class=behavior_info['display_name'],
                                     original_class=result_class,
                                     confidence=confidence,
                                     behavior_level=behavior_info['level'],
                                     behavior_message=behavior_info['message'])
                
            except Exception as e:
                print(f"Prediction error: {e}")
                return render_template('index.html', 
                                     filename=None,
                                     error=f"Error during prediction: {str(e)}")
        else:
            return render_template('index.html', 
                                 filename=None,
                                 error="Invalid file type. Please upload an image (JPG, PNG, JPEG).")
    
    return render_template('index.html', filename=None)

def allowed_file(filename):
    """Check if uploaded file is allowed"""
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

@app.errorhandler(413)
def too_large(e):
    return render_template('index.html', 
                         filename=None,
                         error="File too large. Please upload an image smaller than 5MB.")

@app.errorhandler(500)
def internal_error(error):
    return render_template('index.html', 
                         filename=None,
                         error="Internal server error. Please try again.")

if __name__ == '__main__':
    print("Starting Driver Behavior Detection App...")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Model path: {MODEL_PATH}")
    app.run(debug=True, host='0.0.0.0', port=5000)