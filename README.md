# Hairify Web App: Try On a New Hairstyle with Generative AI

[![tests](https://github.com/ZIADAYMAN81/hairify-web-app/actions/workflows/tests.yml/badge.svg)](https://github.com/ZIADAYMAN81/hairify-web-app/actions/workflows/tests.yml)

> Companion web app to my graduation project [Hairify](https://github.com/ZIADAYMAN81/hairify), The British University in Egypt, 2026. Author: Ziad Ayman.

Upload a photo and see yourself with another hairstyle, in your own hair colour or a new one. The app finds the face, reads the hair, recommends a style, **takes the old hair off, and paints the new hair in the texture of the person's own hair**. Everything runs on your own computer, so the photo never leaves it.

![A photo is uploaded, and the app shows the same person with other hairstyles and hair colours](docs/app.gif)

*The people in these pictures do not exist. An image model invented them, so nobody's photo is needed.*

## Hair that looks real
![Nine results on invented people, each before and after: a woman with big curls gets a pixie cut that keeps her curls, a man with short curls long dark brown waves, a blonde woman chestnut curls, a man with an afro an undercut, and more](docs/photo_mode.jpg)

*A selection of good results. How often it works is written below.*

It works in the same order as a hairdresser:

1. **Look.** A small network from Google marks hair, skin, clothes and glasses. The eyes give the position, size and lean of the head. Beards count as part of the face, braids from behind the neck as part of the hair. Dyed, frizzy hair can look like a hat to that network. It counts as hair if there is more hair above it, if it is scattered over the head, and if the network knows it in a second look in plain brown.
2. **Take off.** If the old hair is bigger than the new style, it is removed first. An image model (Stable Diffusion inpainting) paints what was behind it, starting from a rough picture with wall, shoulders and clothes in their places. Loose strands lying on the face or on clothes are found and cleaned off as well. A plain wall gets its own colour back, worked out from the part that can be seen, so the outline of the old hair hardly shows.
3. **Put on.** A drawing of the new style, scaled to this head, shows the image model where hair goes. **While it paints, the model looks at the person's own hair** and takes over its texture, thickness and shine, so the result does not look like someone else's hair.
4. **Match.** By default the new hair gets the light and colour of the person's own hair, from its shadows to its highlights. When dyed hair is cut short, only its undyed roots count. Skin that is painted beside the hair gets no more colour than this person's own skin, because the image model likes to paint an orange edge there. There are seven other colours to choose from; the model then looks at the person's hair in that colour.
5. **Check.** If old hair is left, bare skin appears where there were clothes, the bald head has a colour that this person's skin never has, something odd stands in the background, or the new style or its colour did not come out, the app paints that part again, up to three times. A wrong skin colour that is still there after that is corrected.

The eyes, nose and mouth are copied from the photo without any change. Clothes that can be seen stay as well, except close to the old and the new hair. The app leaves a hat, a hood or a headscarf alone and says so: in a test with 28 of them, from a turban to a fur hat, it missed one, a thin bridal veil.

### How often it works
A script picked 12 invented people and two random hairstyles for each. Only the first picture the app showed counts. I judged by eye whether each one looks like a real photo, so this is an opinion, not a measurement. After the fixes I did the same with 12 people the app had never seen:

| | Looks real |
|---|---|
| First run | 15 of 24 |
| Same people, after I fixed the causes I found | **20 of 24** |
| 12 new people, first run | **20 of 24** |

The four misses among the first people: a visible line at the hairline, hair set too far back, and an invented collar (twice). Among the new people: a line at the hairline of a white buzz cut, brown locks in grey hair, a pink patch on the forehead, and an afro that was cut off because the head was tilted. The last two causes are fixed since, which makes it 22 of 24.

Judged separately, 42 of the 48 clearly show the chosen style. The other six: a buzz cut that is too long (twice), an undercut with long sides, long straight hair that stayed wavy, a mohawk that looks more like an undercut, and a man bun without the bun.

The test people come from the same image model that paints the hair, so real photos can be harder.

Two things are measured. In all 48 results, every pixel of the eyes, nose and mouth is identical to the photo. And in 46 of 48, a separate face recogniser (InsightFace) finds the person before and after more alike than any two different people in the test. The other two are the woman who looks to the side.

### Your own hair, not someone else's
![A woman with big curls gets a pixie cut, and a man with an afro an undercut. When the model does not look at their hair, both get straight hair. When it does, both keep their own texture](docs/own_hair.jpg)

An image model that only gets the words "dark brown hair" paints somebody's dark brown hair. So here the photo goes through the network next to the picture that is being painted. In the self-attention layers, every part of the painted picture is compared with all its other parts, and in this app also with the parts of the photo that are hair. This needs no extra model and no training ("reference-only" attention), and about two seconds more per picture.

The first steps of a painting decide its shape, the later ones its fine texture. For styles with a pattern of their own, such as straight hair or cornrows, the model therefore looks at the old hair only once the shape is there.

I compared the light-dark detail of new and own hair at four sizes, from single strands to small locks, in the 17 test results that keep the person's own colour:

| | Difference from the own hair (median) | Share of the drawn shape that came out as hair (median) |
|---|---|---|
| Not looking at the own hair | 56% | 67% |
| **Looking at it** | **36%** | 69% |

With the look, the new hair was closer to the person's own in 14 of 17 pictures.

Photo mode uses two pretrained networks that I did not train: [Realistic Vision 5.1 inpainting](https://huggingface.co/Uminosachi/realisticVisionV51_v51VAE-inpainting) and Google's [selfie segmenter](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter). My work is everything around them: finding the head, the drawings that guide the model, the look at the person's own hair, the masks, the colour matching and the checks.

## Hair drawn strand by strand
The image model has to know where the hair goes, so each of the 11 hairstyles is a drawing first. On a computer without a suitable graphics card, the app shows the drawing itself. No pictures of hair are used: each hairstyle is a few guide curves, and code grows thousands of strands along them.

- **Shape:** strands gather into locks, and each has its own wander, wave and length. Curls wind like springs, and braids are three locks weaving over and under each other.
- **Depth:** every point of a strand has a depth, so nearer hair hides the hair behind it.
- **Shine:** strands catch the light where they run across it, an idea from the Kajiya-Kay hair model.

The drawing is fitted to the eyes: their position, how far apart they are, and how much the head leans. I checked this on 189 photos that were not used to build it. "Right" means the hair sits on the head and leaves the eyes, nose and mouth free, with the faces marked by a separate detector (InsightFace).

| Photos | First version | Now |
|---|---|---|
| 96 portraits | 0% right | **100% right** |
| 93 small everyday photos (64 × 64 pixels) | 4% right | **80% right** |

## Front-end (`web/`)
- **Physics-driven layout.** On load, every UI element (logo, buttons, result panel) is a [Matter.js](https://brm.io/matter-js/) rigid body that falls and bounces under gravity. After four seconds the elements animate into a clean, centred layout.
- **Interaction.** File upload with preview, a choice of 11 hairstyles and 8 colours, and a report next to the finished picture with the face shape, the detected hair type and the recommended style. A new choice is shown straight away, and one button paints another version. The page says so when it finds no face, or a hat. Talks to the API with `fetch` and `FormData`.
- **Styling.** A dark, glassmorphism theme in plain CSS (backdrop blur, gradients, transitions). No front-end framework.

## Back-end
| Module | What it does |
|---|---|
| `server.py` | Flask API: serves the UI, `POST /process` (full pipeline), `GET /options`, `GET /health`, `GET /sample` |
| `core/photo_hair.py` | Photo mode: takes the old hair off, puts the new style on, checks the result and tries again |
| `core/hair_finder.py` | The first pretrained network: which pixels are hair, skin, clothes or background |
| `core/image_model.py` | The second one: repaints part of a photo, while looking at the person's own hair |
| `core/hair_look.py` | Reads the light and colour of real hair, names it, and gives it to new hair |
| `core/neural_network.py`, `core/trainer.py` | Fully connected network (12,288 → 64 → 4) with forward pass, backpropagation and training loop written in NumPy, no ML framework |
| `core/face_detector.py` | Finds the face and eyes with OpenCV, also when the head leans; a hand-written skin-tone mask is the fallback |
| `core/landmark_finder.py` | Position, size and lean of the head, worked out from the eyes |
| `core/recommender.py` | Face shape from the proportions of the face → recommended hair texture |
| `core/convolution.py`, `core/edge_detection.py`, `core/segmentation.py` | 2-D convolution, Sobel edges and threshold segmentation from first principles |
| `hairstyles/strands.py`, `hairstyles/styles/` | The strand engine, and 11 hairstyles drawn with it |
| `core/hair_renderer.py`, `core/hair_color.py` | Fits a drawing to the head, and for drawn hair also its colour and its shadow on the skin |
| `gui/` | Optional Tkinter desktop front-end for the same engine |

**Model:** the from-scratch network classifies 4 hair textures (coily, curly, straight, wavy). It reached **46.6% validation accuracy** after 100 epochs on 868 images (chance is 25%). This app is an engineering exercise in building the pipeline by hand. The production classifier for Hairify is the fine-tuned EfficientNet-B3 in the [main repository](https://github.com/ZIADAYMAN81/hairify).

**Limits:**

- It works best on a clear photo taken from the front. A face seen from the side is often missed, and on a head that is turned, the hair can end too early at the back.
- What was hidden behind the old hair is invented: ears, the sides of the face, the forehead under a fringe, or a pattern on a shirt can differ from reality.
- Thick braids that lie on clothes can be taken for clothes, and then they stay.
- When in doubt, the app takes something on the head for a hat and changes nothing. That can happen with a big flower in the hair, or with hair that is bleached white.
- A tiara, a crown or a headband is not recognised, and disappears with the hair.
- Single hairs lying on the neck are cleaned off, but not at the edge of a beard, because there they look just like it.
- The new hair follows the person's own texture, so very curly hair keeps some of its waves in "Long Straight", and a buzz cut can come out a little too long.
- A buzz cut on blonde or white hair can show a line at the hairline.
- Results vary. If one looks wrong, another try often fixes it.
- The face shape is a rough estimate from the proportions of the face.

## Run it
```bash
pip install -r requirements.txt
python server.py                    # then open http://localhost:5000
python tools/hairstyle_gallery.py   # optional: draws the picture of all the hairstyles
```
This shows drawn hair. **For real-looking hair** you need an NVIDIA graphics card with about 4 GB of memory:

```bash
# first install PyTorch with CUDA: https://pytorch.org/get-started/locally/
pip install -r requirements-photo.txt
python tools/get_photo_models.py    # once, 2.2 GB
python server.py
```
On a laptop RTX 3060, a new style takes about 12 seconds, or about 20 when the old hair has to come off first. It takes longer when a part has to be painted again.

The trained weights (`data/best_model_weights.json`) are included. To retrain on your own labelled folders in `data/dataset/<class>/`, run `python main.py --train`.

## Tests
```bash
python -m pytest -q tests    # 140 tests: face finding, hair placement, photo mode, colours, the whole app
```
The rules of photo mode are tested with small stand-ins for the two networks, so the tests need no graphics card and no download. Two of the rules: the eyes, nose and mouth must stay identical, pixel for pixel, and nobody loses their clothes.

## Notes
- No sample photos are bundled (privacy), so the **Example** button reports that and asks you to upload your own photo.
- The tests use a drawn mannequin and one public-domain NASA portrait, which is only used to check that a real face is found.
- Only change the hair of people who agree to it.

## Tech stack
HTML5 · CSS3 · JavaScript (ES6, Fetch API) · Matter.js · Python · Flask · NumPy · OpenCV · Pillow · PyTorch · Diffusers (Stable Diffusion inpainting) · LiteRT · pytest

## License
The code is MIT, see [LICENSE](LICENSE). The downloaded networks have their own licences: [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) for the image model, which rules out harmful uses, and Apache 2.0 for the hair finder.
