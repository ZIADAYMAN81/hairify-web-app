import os
import base64
import threading
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
try:
    from flask_cors import CORS  # optional: only needed if the UI is served from another origin
except ImportError:
    CORS = None
from PIL import Image, ImageOps

# Import Hairify Core
from core.image_loader import save_image
from core.neural_network import NeuralNetwork
from core.face_detector import detect_face, face_proportions
from core.hair_color import natural_hair_color
from core.hair_look import COLOURS
from core.hair_renderer import alpha_composite, cast_shadow, place_hair
from core.landmark_finder import find_landmarks
from core.recommender import get_face_shape, recommend_style
from hairstyles.style_catalog import CATALOG

app = Flask(__name__, static_folder='web', static_url_path='')
if CORS:
    CORS(app)

# Configuration
UPLOAD_FOLDER = 'data/input'
OUTPUT_FOLDER = 'data/output'
WEIGHTS_PATH = 'data/best_model_weights.json'
CLASS_NAMES = ["coily", "curly", "straight", "wavy"]
MAX_SIDE = 1600  # longest side of the photo the app works on, in pixels
RECOMMENDED, OWN_COLOUR = "Recommended for me", "My own"

# Recommended hair type -> hairstyle, and the size it is drawn at
STYLES = {"straight": "Long Straight", "wavy": "Long Wavy", "curly": "Loose Curls", "coily": "Curly Afro"}
HAIR_SIZE = (640, 832)

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def get_network():
    if not os.path.exists(WEIGHTS_PATH):
        return None
    nn = NeuralNetwork([12288, 64, 4])
    nn.load_weights(WEIGHTS_PATH)
    return nn

def open_photo(path):
    """The photo the right way up (phones store the rotation separately) and no larger than needed."""
    photo = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    photo.thumbnail((MAX_SIDE, MAX_SIDE))
    return photo

# Real-looking hair needs an image model and a graphics card. Without them, the app shows the drawn hair.
photo_hair = None
_loading = None
_painting = threading.Lock()    # one picture at a time

def load_photo_hair():
    global photo_hair
    try:
        from core.hair_finder import HairFinder
        from core.image_model import ImageModel
        from core.photo_hair import PhotoHair
        photo_hair = PhotoHair(HairFinder(), ImageModel())
        print("Photo mode is on: hairstyles will look like real hair.", flush=True)
    except Exception as reason:
        print(f"Photo mode is off, so hairstyles will be drawn. The README says how to turn it on. ({type(reason).__name__}: {reason})", flush=True)

def photo_mode():
    """The photo hairdresser once it has loaded, or nothing when this computer cannot run it."""
    if _loading is not None:
        _loading.join()
    return photo_hair

def understand(photo, hair_type):
    """What the app finds out about the person in the photo (H, W, 4): where the head is, and what would suit them."""
    face = detect_face(photo)
    face_shape = get_face_shape(*face_proportions(photo[:, :, :3], face))
    return find_landmarks(face), {"face_found": face.found, "face_shape": face_shape,
                                  "recommended_style": recommend_style(face_shape, hair_type)}

def fit_hairstyle(photo, hair_type, style=None, colour=None):
    """
    The drawn hairstyle for the person in the photo (H, W, 4), placed on their head. By default it is the
    recommended one in their own hair colour. Returns the hair alone, where the head is, and what was found.
    """
    landmarks, found = understand(photo, hair_type)
    if colour in COLOURS:
        color = COLOURS[colour].rgb
    else:
        color = natural_hair_color(photo, landmarks) if found["face_found"] else None
    hair = CATALOG[style or STYLES[found["recommended_style"]]].generate_overlay(*HAIR_SIZE, color=color)
    return place_hair(hair, landmarks, photo.shape[1::-1]), landmarks, found

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/sample', methods=['GET'])
def get_sample():
    try:
        dataset_dir = 'data/dataset'
        if not os.path.isdir(dataset_dir):
            return jsonify({"success": False, "error": "No sample dataset is bundled with the repository. Upload your own photo instead."}), 404
        classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
        if not classes:
            return jsonify({"success": False, "error": "Dataset empty"}), 404
        
        random_class = np.random.choice(classes)
        class_dir = os.path.join(dataset_dir, random_class)
        images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not images:
            return jsonify({"success": False, "error": "No images in dataset"}), 404
            
        random_image = np.random.choice(images)
        image_path = os.path.join(class_dir, random_image)
        
        with open(image_path, "rb") as img_file:
            base64_string = base64.b64encode(img_file.read()).decode('utf-8')
            
        return jsonify({
            "success": True, 
            "image": f"data:image/png;base64,{base64_string}",
            "filename": random_image
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/options', methods=['GET'])
def options():
    """What the page can offer: hairstyles, and colours with a sample of each."""
    return jsonify({
        "styles": [RECOMMENDED] + list(CATALOG),
        "colours": [{"name": OWN_COLOUR, "sample": None}] +
                   [{"name": name, "sample": "rgb({}, {}, {})".format(*look.rgb)} for name, look in COLOURS.items()],
    })

@app.route('/health', methods=['GET'])
def health():
    model_exists = os.path.exists(WEIGHTS_PATH)
    return jsonify({"status": "ok", "model_loaded": model_exists})

@app.route('/process', methods=['POST'])
def process_image():
    try:
        if 'image' not in request.files:
            return jsonify({"success": False, "error": "No image uploaded"}), 400
        
        style = request.form.get('style') or RECOMMENDED
        colour = request.form.get('colour') or OWN_COLOUR
        if style not in (RECOMMENDED, *CATALOG) or colour not in (OWN_COLOUR, *COLOURS):
            return jsonify({"success": False, "error": "Unknown hairstyle or colour"}), 400
        attempt = request.form.get('attempt', 0, type=int)

        file = request.files['image']
        input_path = os.path.join(UPLOAD_FOLDER, "uploaded.jpg")
        file.save(input_path)

        # 1. Load Components
        nn = get_network()
        if nn is None:
            return jsonify({"success": False, "error": "Model not trained yet"}), 500

        # 2. Analyze Current State (Neural Network)
        original_img = open_photo(input_path)
        resized_img = original_img.resize((64, 64))
        pixel_data = np.array(resized_img, dtype=np.float32)
        input_vector = (pixel_data.flatten() / 255.0)
        
        prediction = nn.predict(input_vector, CLASS_NAMES)
        current_hair_type = prediction["class_name"]

        # 3. Find the face, choose a hairstyle and put it on the head
        photo = np.array(original_img.convert('RGBA'))
        landmarks, found = understand(photo, current_hair_type)
        chosen = STYLES[found["recommended_style"]] if style == RECOMMENDED else style
        hairdresser = photo_mode()
        if not found["face_found"]:
            method, result_array = "none", photo[:, :, :3]          # better no new hair than hair in the wrong place
        elif hairdresser:
            method = "photo"
            with _painting:
                result_array, done = hairdresser.change(photo[:, :, :3], landmarks, chosen, COLOURS.get(colour), seed=1 + attempt)
            found["head_covered"] = done["head_covered"]
        else:
            method = "drawn"
            hair, landmarks, _ = fit_hairstyle(photo, current_hair_type, chosen, colour)
            result_array = alpha_composite(cast_shadow(photo, hair, landmarks), hair)[:, :, :3]

        # Save and Encode
        output_path = os.path.join(OUTPUT_FOLDER, "result.png")
        save_image(result_array, output_path)
        
        with open(output_path, "rb") as img_file:
            base64_string = base64.b64encode(img_file.read()).decode('utf-8')

        return jsonify({
            "success": True,
            "detected_hair": current_hair_type,
            **found,
            "hairstyle": chosen,
            "colour": colour,
            "method": method,
            "confidence": round(prediction["confidence"] * 100, 1),
            "result_image": f"data:image/png;base64,{base64_string}"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

def draw_ahead():
    """Each hairstyle takes a second or two to draw the first time, so have them ready."""
    for name in STYLES.values():
        CATALOG[name].generate_overlay(*HAIR_SIZE)

if __name__ == '__main__':
    _loading = threading.Thread(target=load_photo_hair, daemon=True)
    _loading.start()
    threading.Thread(target=draw_ahead, daemon=True).start()
    app.run(host='127.0.0.1', port=5000)    # only this computer can reach it, because it receives photos
