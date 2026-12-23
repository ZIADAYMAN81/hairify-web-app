"""
Download the two networks that photo mode needs, about 2.2 GB in total. Run it once:

    python tools/get_photo_models.py
"""
import hashlib
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.hair_finder import MODEL_PATH
from core.image_model import MODEL, REVISION

FINDER = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/"
          "selfie_multiclass_256x256.tflite")
FINDER_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
# Only what the app uses. Safetensors files hold numbers, not code.
PARTS = ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json", "text_encoder/model.safetensors",
         "unet/config.json", "unet/diffusion_pytorch_model.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]


def main() -> None:
    from huggingface_hub import snapshot_download

    print("1 of 2: hair finder from Google (16 MB)")
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with urllib.request.urlopen(FINDER) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != FINDER_SHA256:
            raise SystemExit("The hair finder is not the file that was expected, so it was not saved.")
        with open(MODEL_PATH, "wb") as file:
            file.write(data)

    print(f"2 of 2: image model {MODEL} from Hugging Face (2.1 GB)")
    snapshot_download(MODEL, revision=REVISION, allow_patterns=PARTS)
    print("Done. Start the app with: python server.py")


if __name__ == "__main__":
    main()
