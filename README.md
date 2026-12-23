# Hairify Web App: Hairstyle Recommendation with a Physics-Driven UI

[![tests](https://github.com/ZIADAYMAN81/hairify-web-app/actions/workflows/tests.yml/badge.svg)](https://github.com/ZIADAYMAN81/hairify-web-app/actions/workflows/tests.yml)

> Companion web app to my graduation project [Hairify](https://github.com/ZIADAYMAN81/hairify), The British University in Egypt, 2026. Author: Ziad Ayman.

A browser front-end built with **HTML, CSS and JavaScript** and a **Flask** API. Upload a photo; the back-end detects the face, classifies the current hair texture with a neural network written from scratch in NumPy, recommends a style for the detected face shape, and returns the photo with the new hairstyle overlaid.

![The buttons fall and settle into place, a photo of a mannequin with short red hair is uploaded, and the app shows it with long wavy hair in the same red](docs/app.gif)

*The app at work. The person is a drawn mannequin, so nobody's photo is needed.*

## Hair drawn strand by strand
![Eleven hairstyles in different colours on mannequins, from long and wavy to an afro, braids and a buzz cut](docs/hairstyles.jpg)

No pictures of hair are used. Each hairstyle is a few guide curves, and code grows thousands of strands along them:

- **Shape:** strands gather into locks, and each has its own wander, wave and length. Curls wind like springs, and braids are three locks weaving over and under each other.
- **Depth:** every point of a strand has a depth, so nearer hair hides the hair behind it.
- **Shine:** strands catch the light where they run across it, an idea from the Kajiya-Kay hair model.
- **Colour:** the new hair takes the person's own hair colour, read from the photo.

The web page chooses between long straight, long wavy, loose curls and an afro. The desktop version offers all eleven hairstyles.

## Does the hair land in the right place?
The hair is fitted to the eyes: their position, how far apart they are, and how much the head leans. I checked the whole app on 189 photos that were not used to build it. "Right" means the hair sits on the head and leaves the eyes, nose and mouth free, with the faces marked by a separate detector (InsightFace).

| Photos | First version | Now |
|---|---|---|
| 96 portraits | 0% right | **100% right** |
| 93 small everyday photos (64 × 64 pixels) | 4% right | **80% right** |

The first version took anything skin-coloured for a face, so it usually covered the face with hair.

## Front-end (`web/`)
- **Physics-driven layout.** On load, every UI element (logo, buttons, result panel) is a [Matter.js](https://brm.io/matter-js/) rigid body that falls and bounces under gravity. After four seconds the elements animate into a clean, centred layout.
- **Interaction.** File upload with preview, a processing spinner, and a report next to the finished picture with the detected hair type, face shape and recommended style. It says so when no face was found. Talks to the API with `fetch` and `FormData`.
- **Styling.** A dark, glassmorphism theme in plain CSS (backdrop blur, gradients, transitions). No front-end framework.

## Back-end
| Module | What it does |
|---|---|
| `server.py` | Flask API: serves the UI, `POST /process` (full pipeline), `GET /health`, `GET /sample` |
| `core/neural_network.py`, `core/trainer.py` | Fully connected network (12,288 → 64 → 4) with forward pass, backpropagation and training loop written in NumPy, no ML framework |
| `core/face_detector.py` | Finds the face and eyes with OpenCV, also when the head leans; a hand-written skin-tone mask is the fallback |
| `core/landmark_finder.py` | Position, size and lean of the head, worked out from the eyes |
| `core/recommender.py` | Face shape from the proportions of the face → recommended hair texture |
| `core/convolution.py`, `core/edge_detection.py`, `core/segmentation.py` | 2-D convolution, Sobel edges and threshold segmentation from first principles |
| `hairstyles/strands.py`, `hairstyles/styles/` | The strand engine, and 11 hairstyles drawn with it |
| `core/hair_renderer.py`, `core/hair_color.py` | Fits the hair to the head, matches its colour, casts its shadow on the skin and blends it into the photo |
| `gui/` | Optional Tkinter desktop front-end for the same engine |

**Model:** the from-scratch network classifies 4 hair textures (coily, curly, straight, wavy). It reached **46.6% validation accuracy** after 100 epochs on 868 images (chance is 25%). This app is an engineering exercise in building the pipeline by hand. The production classifier for Hairify is the fine-tuned EfficientNet-B3 in the [main repository](https://github.com/ZIADAYMAN81/hairify).

**Limits:**

- It works best on a clear photo taken from the front. A face seen from the side is often missed.
- The person's own hair is not removed, so hair that is bigger than the new style still shows around it.
- The face shape is a rough estimate from the proportions of the face.

## Run it
```bash
pip install -r requirements.txt
python server.py                    # then open http://localhost:5000
python tools/hairstyle_gallery.py   # optional: draws the picture of all the hairstyles
```
The trained weights (`data/best_model_weights.json`) are included. To retrain on your own labelled folders in `data/dataset/<class>/`, run `python main.py --train`.

## Tests
```bash
python -m pytest -q tests    # 44 tests: face finding, hair placement and colour, geometry helpers, the whole app
```

## Notes
- No sample photos are bundled (privacy), so the **Example** button reports that and asks you to upload your own photo.
- The tests use a drawn mannequin and one public-domain NASA portrait, which is only used to check that a real face is found.

## Tech stack
HTML5 · CSS3 · JavaScript (ES6, Fetch API) · Matter.js · Python · Flask · NumPy · OpenCV · Pillow · pytest

## License
MIT, see [LICENSE](LICENSE).
