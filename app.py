import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
import json
from datetime import datetime
import traceback
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

class Config:
    PROJECT_ROOT = Path(__file__).parent
    MODELS_DIR = PROJECT_ROOT / "models"
    DATA_DIR = PROJECT_ROOT / "data"
    STATIC_DIR = PROJECT_ROOT / "static"
    UPLOADS_DIR = STATIC_DIR / "uploads"
    SHARP_IMAGES_DIR = STATIC_DIR / "sharp"
    RESULTS_DIR = STATIC_DIR / "results"
    
    for directory in [MODELS_DIR, DATA_DIR, STATIC_DIR, UPLOADS_DIR, SHARP_IMAGES_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    
    MAX_UPLOAD_SIZE = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    CIFAR10_CLASSES = {
        0: "Airplane", 1: "Automobile", 2: "Bird", 3: "Cat", 4: "Deer",
        5: "Dog", 6: "Frog", 7: "Horse", 8: "Ship", 9: "Truck"
    }

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_UPLOAD_SIZE
app.config['UPLOAD_FOLDER'] = Config.UPLOADS_DIR

class AppState:
    def __init__(self):
        self.cifar10_features = None
        self.cifar10_images_metadata = None
        self.scaler = None
        self.pca = None
        self.feature_extractor = None
        self.is_initialized = False
        self.initialization_progress = {"status": "pending", "message": ""}
    
    def update_progress(self, status, message):
        self.initialization_progress = {"status": status, "message": message}
        print(f"[{status}] {message}")

state = AppState()

def save_original_cifar_image(img_array, index):
    """Save original 32x32 CIFAR-10 image."""
    pil_img = Image.fromarray(img_array.astype("uint8"), "RGB")
    filename = f"cifar10_orig_{index:04d}.png"
    filepath = Config.SHARP_IMAGES_DIR / filename
    pil_img.save(filepath, "PNG", quality=95)
    return f"/static/sharp/{filename}"

def build_feature_extractor():
    """Build feature extractor with ResNet50."""
    base_model = tf.keras.applications.ResNet50(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization()
    ])
    return model

def extract_features(img_normalized, model):
    """
    Extract features from image.
    img_normalized: Image in [0, 1] float range
    """
    # Resize to 224x224
    img_resized = tf.image.resize(
        img_normalized[None, ...], 
        (224, 224), 
        method="lanczos3"
    ).numpy()[0]
    
    # CRITICAL: ResNet50 expects [-1, 1] range after preprocessing
    # Convert [0, 1] to [0, 255] then apply preprocess_input
    img_uint8 = (img_resized * 255.0).astype(np.float32)
    img_preprocessed = tf.keras.applications.resnet50.preprocess_input(img_uint8)
    
    # Extract features
    features = model.predict(img_preprocessed[None, ...], verbose=0)
    return features[0]

def initialize_system():
    """Initialize CIFAR-10 data with feature extraction."""
    try:
        state.update_progress("loading", "Loading CIFAR-10 dataset...")
        
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        # Normalize to [0, 1]
        x_train = x_train.astype(np.float32) / 255.0
        y_train = y_train.flatten()
        
        num_samples = min(2000, len(x_train))
        x_train = x_train[:num_samples]
        y_train = y_train[:num_samples]
        
        state.update_progress("building", "Building feature extractor (ResNet50)...")
        feature_extractor = build_feature_extractor()
        state.feature_extractor = feature_extractor
        
        state.update_progress("extracting", "Extracting features from CIFAR-10 images...")
        features_list = []
        state.cifar10_images_metadata = []
        
        for i in range(num_samples):
            # Save original 32x32 image
            orig_uint8 = (x_train[i] * 255).astype(np.uint8)
            img_path = save_original_cifar_image(orig_uint8, i)
            
            # Extract features using same pipeline as user images
            features = extract_features(x_train[i], feature_extractor)
            features_list.append(features)
            
            state.cifar10_images_metadata.append({
                "index": i,
                "path": img_path,
                "label": int(y_train[i]),
                "class_name": Config.CIFAR10_CLASSES[int(y_train[i])]
            })
            
            if (i + 1) % 200 == 0:
                state.update_progress(
                    "extracting", 
                    f"Extracted features: {i + 1}/{num_samples}"
                )
        
        state.update_progress("normalizing", "Normalizing features...")
        cifar10_features = np.array(features_list)
        
        # Normalize features
        scaler = StandardScaler()
        cifar10_features_normalized = scaler.fit_transform(cifar10_features)
        
        state.update_progress("reducing", "Applying PCA...")
        pca = PCA(n_components=128, random_state=42)
        cifar10_features_pca = pca.fit_transform(cifar10_features_normalized)
        
        state.cifar10_features = cifar10_features_pca
        state.scaler = scaler
        state.pca = pca
        
        state.update_progress("complete", f"Initialized with {num_samples} CIFAR-10 images")
        state.is_initialized = True
        
        print(f"\n✓ System initialized successfully!")
        print(f"✓ Loaded {num_samples} CIFAR-10 images (200 per class)")
        print(f"✓ Features extracted: {state.cifar10_features.shape}")
        print(f"✓ Memory allocated: ~{(2000 * 256 * 4) / (1024**2):.1f}MB\n")
        
    except Exception as e:
        error_msg = f"Initialization failed: {str(e)}"
        state.update_progress("error", error_msg)
        print(f"ERROR: {error_msg}")
        traceback.print_exc()
        raise

def find_similar_images(user_img_array, top_k=6):
    """
    Find similar images using IDENTICAL preprocessing for user image and CIFAR-10.
    """
    try:
        # Ensure [0, 1] range
        if user_img_array.max() > 1.0:
            user_img_array = user_img_array / 255.0
        
        print(f"\n[DEBUG] User image shape: {user_img_array.shape}")
        print(f"[DEBUG] User image range: [{user_img_array.min():.3f}, {user_img_array.max():.3f}]")
        
        # Extract features using EXACT SAME pipeline as CIFAR-10
        user_features = extract_features(user_img_array, state.feature_extractor)
        
        print(f"[DEBUG] User features shape: {user_features.shape}")
        print(f"[DEBUG] User features norm: {np.linalg.norm(user_features):.3f}")
        
        # Normalize using training scaler
        user_features_normalized = state.scaler.transform([user_features])[0]
        user_features_pca = state.pca.transform([user_features_normalized])[0]
        
        print(f"[DEBUG] User PCA features shape: {user_features_pca.shape}")
        
        # Compute cosine similarity
        similarities = cosine_similarity(
            [user_features_pca], 
            state.cifar10_features
        )[0]
        
        print(f"[DEBUG] Similarity scores range: [{similarities.min():.4f}, {similarities.max():.4f}]")
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        print(f"[DEBUG] Top indices: {top_indices}")
        print(f"[DEBUG] Top similarities: {similarities[top_indices]}")
        print(f"[DEBUG] Top classes: {[state.cifar10_images_metadata[idx]['class_name'] for idx in top_indices]}\n")
        
        results = []
        for idx in top_indices:
            metadata = state.cifar10_images_metadata[idx]
            results.append({
                "index": metadata["index"],
                "path": metadata["path"],
                "label": metadata["label"],
                "class_name": metadata["class_name"],
                "similarity": float(similarities[idx])
            })
        
        return results
    
    except Exception as e:
        print(f"Error in find_similar_images: {str(e)}")
        traceback.print_exc()
        raise

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def process_upload(file):
    """
    Process uploaded file - returns [0, 1] normalized float array.
    """
    try:
        img = Image.open(file.stream)
        
        if img.mode != "RGB":
            img = img.convert("RGB")
        
        # Resize if too large
        max_size = (512, 512)
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy and normalize to [0, 1]
        img_array = np.array(img).astype(np.float32) / 255.0
        
        return img_array
    except Exception as e:
        raise ValueError(f"Failed to process image: {str(e)}")

@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')

@app.route('/api/status')
def get_status():
    """Get initialization status."""
    return jsonify(state.initialization_progress)

@app.route('/api/similar', methods=['POST'])
def get_similar():
    """Find similar CIFAR-10 images for uploaded image."""
    try:
        if not state.is_initialized:
            return jsonify({"error": "System not initialized yet"}), 503
        
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        file = request.files['file']
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type"}), 400
        
        img_array = process_upload(file)
        similar_images = find_similar_images(img_array, top_k=6)
        
        return jsonify({
            "success": True,
            "upload_shape": list(img_array.shape),
            "similar_images": similar_images,
            "timestamp": datetime.now().isoformat()
        })
    
    except Exception as e:
        print(f"Error in /api/similar: {str(e)}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files."""
    return send_from_directory(Config.STATIC_DIR, filename)

@app.route('/static/uploads/<path:filename>')
def serve_uploads(filename):
    """Serve uploaded files."""
    return send_from_directory(Config.UPLOADS_DIR, filename)

@app.route('/static/sharp/<path:filename>')
def serve_sharp(filename):
    """Serve CIFAR-10 images."""
    return send_from_directory(Config.SHARP_IMAGES_DIR, filename)

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return jsonify({"error": "File too large (max 16MB)"}), 413

@app.errorhandler(500)
def internal_error(error):
    """Handle internal server error."""
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    print("=" * 80)
    print("🚀 CIFAR-10 SIMILARITY SEARCH ENGINE - 2000 IMAGES")
    print("=" * 80)
    
    try:
        initialize_system()
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        sys.exit(1)
    
    print("✓ Starting Flask server...")
    print("✓ Visit: http://localhost:5000")
    print("✓ Press CTRL+C to stop")
    print("=" * 80 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
