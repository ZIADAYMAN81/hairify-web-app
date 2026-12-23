"""
The rules of photo mode, tested on a mannequin with stand-ins for the two networks, so no graphics card or
download is needed: the face and the clothes are never repainted, the old hair is gone, and the new hair has the
right colour.
"""
import io
import os
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(ROOT)

import server
from core.hair_finder import BACKGROUND, BODY, CLOTHES, FACE, HAIR
from core.hair_look import COLOURS, give_look, read_look, to_lab
from core.hair_renderer import alpha_composite, place_hair
from core.landmark_finder import LandmarkResult
from core.photo_hair import NO_HAIR, PhotoHair, calm_wall, even_out, grow, look_at
from hairstyles.style_catalog import CATALOG
from mannequin import EYES, UNIT, mannequin

W, H = 320, 416                                         # half the size of the drawing, to be quick
HEAD = LandmarkResult(eyes=(EYES[0] / 2, EYES[1] / 2), unit=UNIT / 2)
BLACK = COLOURS["Black"].rgb


def person(style=None) -> np.ndarray:
    """The mannequin, bald or with a hairstyle. Its shadows are lightened, so that only hair is dark."""
    bald = np.dstack([np.maximum(mannequin(W), np.array((116, 92, 77), np.uint8)), np.full((H, W), 255, np.uint8)])
    if style is None:
        return bald[..., :3].copy()
    hair = place_hair(CATALOG[style].generate_overlay(640, 832, color=BLACK), HEAD, (W, H))
    return alpha_composite(bald, hair)[..., :3].copy()


def finder(photo) -> np.ndarray:
    """Stand-in for the hair finder: on the mannequin, the wall is blueish and hair is dark."""
    photo = photo.astype(int)
    hair = photo.max(axis=2) < 105
    wall = ~hair & (photo[..., 2] >= photo[..., 0] + 4)
    chances = np.zeros(photo.shape[:2] + (6,), np.float32)
    for kind, where in ((HAIR, hair), (BACKGROUND, wall), (FACE, ~hair & ~wall)):
        chances[..., kind] = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 0.8)
    return chances


class Painter:
    """Stand-in for the image model: it "paints" what it is given to start from, and spoils everything else."""

    def __init__(self, clumsy=0):
        self.jobs, self.clumsy, self.seen_hair = [], clumsy, []

    def __call__(self, picture, mask, prompt, avoid, strength, guidance, seed, own_hair=None):
        self.jobs.append("take off" if prompt == NO_HAIR else "put on")
        self.seen_hair.append(own_hair)
        painted = picture.copy()
        if self.clumsy and prompt == NO_HAIR:           # leaves the hair on, the first few times
            self.clumsy -= 1
            painted[mask] = BLACK
        painted[~mask] = (painted[~mask].astype(int) + 128) % 256
        return painted


def change(photo, style, look=None, painter=None):
    painter = painter or Painter()
    result, report = PhotoHair(finder, painter).change(photo, HEAD, style, look)
    return result, report, painter


def dark(photo, x, y) -> float:
    """Share of dark pixels around a point in head coordinates."""
    px, py = (int(round(v)) for v in HEAD.to_photo(x, y))
    return float((photo[py - 6:py + 7, px - 6:px + 7].max(axis=2) < 105).mean())


@pytest.mark.parametrize("old, style", [("Long Wavy", style) for style in CATALOG] + [(None, "Undercut"), ("Buzz Cut", "Pixie Cut")])
def test_eyes_nose_and_mouth_are_never_repainted(old, style):
    before = person(old)
    after, _, _ = change(before, style)
    face = look_at(before, HEAD, finder, (0, 0, W, H)).eyes_nose_mouth
    assert np.array_equal(after[face], before[face])


def test_the_rest_of_the_photo_stays_the_same():
    before = person("Buzz Cut")
    after, _, _ = change(before, "Undercut")
    y, x = np.mgrid[0:H, 0:W]
    hx, hy = HEAD.to_head(x, y)
    far = (np.abs(hx) > 1.9) | (hy > 1.0)
    assert np.array_equal(after[far], before[far])


@pytest.mark.parametrize("style", ["Buzz Cut", "Pixie Cut", "Undercut", "Bob Cut"])
def test_long_hair_is_taken_off_before_shorter_hair_is_put_on(style):
    before = person("Long Wavy")
    after, report, painter = change(before, style)
    assert report["took_off_old_hair"] and painter.jobs[0] == "take off" and painter.jobs[-1] == "put on"
    for x, y in ((-1.4, 2.2), (1.4, 2.2)):              # where only the long hair was
        assert dark(before, x, y) > 0.8 and dark(after, x, y) < 0.05
    assert dark(after, 0, -1.45) > 0.5, "there is no new hair on top of the head"


def test_hair_that_disappears_under_the_new_style_is_not_taken_off_first():
    _, report, painter = change(person("Buzz Cut"), "Long Wavy")
    assert not report["took_off_old_hair"] and painter.jobs == ["put on"]


def test_it_tries_again_when_old_hair_is_left():
    after, report, painter = change(person("Long Wavy"), "Buzz Cut", painter=Painter(clumsy=2))
    assert painter.jobs[:3] == ["take off"] * 3 and report["old_hair_left"] < 0.05
    assert dark(after, 1.4, 2.2) < 0.05


def test_another_colour_does_not_take_the_hair_off_again():
    painter = Painter()
    hairdresser, photo = PhotoHair(finder, painter), person("Long Wavy")
    hairdresser.change(photo, HEAD, "Buzz Cut")
    hairdresser.change(photo, HEAD, "Buzz Cut", COLOURS["Dark brown"])
    assert painter.jobs == ["take off", "put on", "put on"]


def test_a_shiny_bald_head_does_not_show_above_the_new_hair():
    shines = lambda photo: (photo[..., 0] > 225) & (photo[..., 0].astype(int) > photo[..., 2].astype(int) + 20)

    class Polisher(Painter):
        def __call__(self, picture, mask, prompt, *settings):
            painted = super().__call__(picture, mask, prompt, *settings)
            if prompt == NO_HAIR:
                x, y = HEAD.to_photo(0, -1.62)
                cv2.ellipse(painted, (int(x), int(y)), (int(0.70 * HEAD.unit), int(0.42 * HEAD.unit)), 0, 0, 360, (255, 238, 205), -1)
            return painted

    def takes_the_shine_for_clothes(photo):
        chances = finder(photo)
        chances[shines(photo)] = np.eye(6, dtype=np.float32)[CLOTHES]
        return chances

    hairdresser = PhotoHair(takes_the_shine_for_clothes, Polisher())
    after, _ = hairdresser.change(person("Long Wavy"), HEAD, "Buzz Cut")
    _, y = HEAD.to_head(*np.meshgrid(np.arange(W), np.arange(H)))
    top = y < -1.1
    shiny = shines(hairdresser._bare[2])[top].sum()
    assert shiny > 3000 and shines(after)[top].sum() < 0.02 * shiny


def test_braids_from_behind_the_neck_belong_to_the_person_and_other_heads_do_not():
    photo = person()
    at = lambda x, y: tuple(int(round(v)) for v in HEAD.to_photo(x, y))
    cv2.rectangle(photo, at(0.75, 1.5), at(1.05, 2.7), BLACK, -1)
    cv2.rectangle(photo, at(2.05, -0.6), at(2.40, 0.4), BLACK, -1)
    hair = look_at(photo, HEAD, finder, (0, 0, W, H)).hair(0.35)
    braid, neighbour = at(0.9, 2.2), at(2.2, 0)
    assert hair[braid[1], braid[0]] and not hair[neighbour[1], neighbour[0]]


def test_a_long_beard_belongs_to_the_face_and_hair_beside_the_neck_does_not():
    at = lambda x, y: tuple(int(round(v)) for v in HEAD.to_photo(x, y))
    beard, long_hair = person(), person()
    cv2.rectangle(beard, at(-0.75, 1.7), at(0.75, 3.0), BLACK, -1)                      # its sides look like hair
    cv2.rectangle(beard, at(-0.45, 1.7), at(0.45, 3.0), (125, 105, 88), -1)             # and its middle like skin
    for x in np.linspace(-0.42, 0.42, 16):
        cv2.line(beard, at(x, 1.25), at(x, 1.75), BLACK, 1)
    cv2.rectangle(long_hair, at(0.55, 0.9), at(1.0, 3.0), BLACK, -1)
    sees_hair = lambda photo: look_at(photo, HEAD, finder, (0, 0, W, H)).hair(0.35)
    (bx, by), (hx, hy) = at(0.6, 2.5), at(0.75, 2.5)
    assert not sees_hair(beard)[by, bx] and sees_hair(long_hair)[hy, hx]


def test_strands_on_the_face_are_found_and_wrinkles_are_not():
    photo = person("Long Straight")
    at = lambda x, y: tuple(int(round(v)) for v in HEAD.to_photo(x, y))
    cv2.line(photo, at(-0.95, -0.3), at(-0.62, 0.55), BLACK, 3, cv2.LINE_AA)            # a loose strand
    for y in (-0.62, -0.70):
        cv2.line(photo, at(-0.25, y), at(0.25, y), (165, 125, 105), 1, cv2.LINE_AA)     # lines on the forehead
    found = look_at(photo, HEAD, finder, (0, 0, W, H)).hair_on_face()
    near = lambda x, y: found[at(x, y)[1] - 3:at(x, y)[1] + 4, at(x, y)[0] - 3:at(x, y)[0] + 4].any()
    assert near(-0.70, 0.35)
    assert not near(0, -0.62) and not near(0, -0.70)


# ---- Clothes ----

SHIRT, SKIN = (40, 120, 60), (200, 158, 132)


def dressed(style):
    """The mannequin with long hair over a green shirt. Also says where the shirt is, and which part is clear of the hair."""
    photo = person(style)
    y, x = np.mgrid[0:H, 0:W]
    _, hy = HEAD.to_head(x, y)
    bald = person()
    shirt = (hy > 2.0) & (bald[..., 0].astype(int) > bald[..., 2].astype(int) + 10)        # the wall is blueish
    hair = photo.max(axis=2) < 105
    photo[shirt & ~hair] = SHIRT
    return photo, shirt, shirt & ~grow(hair, 0.30 * HEAD.unit)


def finder_of_clothes(photo) -> np.ndarray:
    chances = finder(photo)
    r, g, b = (photo[..., c].astype(int) for c in range(3))
    chances[(g > r + 25) & (g > b + 25)] = np.eye(6, dtype=np.float32)[CLOTHES]
    chances[np.abs(photo.astype(int) - SKIN).max(axis=2) < 6] = np.eye(6, dtype=np.float32)[BODY]
    return chances


def test_clothes_are_not_painted_away_from_the_hair():
    before, _, visible = dressed("Long Wavy")
    after, report = PhotoHair(finder_of_clothes, Painter()).change(before, HEAD, "Buzz Cut")
    assert report["took_off_old_hair"] and visible.sum() > 1000
    assert np.array_equal(after[visible], before[visible])


class Watcher(Painter):
    """Remembers every area it was asked to paint while the hair is taken off."""
    def __call__(self, picture, mask, prompt, *settings):
        if prompt == NO_HAIR:
            self.areas = getattr(self, "areas", []) + [mask.copy()]
        return super().__call__(picture, mask, prompt, *settings)


def pixel(x, y):
    return tuple(int(round(v)) for v in HEAD.to_photo(x, y))


def test_a_single_hair_on_the_shirt_is_filled_in_and_not_given_to_the_image_model():
    before, _, _ = dressed("Bob Cut")
    cv2.rectangle(before, pixel(0.75, 1.2), pixel(1.2, 2.5), BLACK, -1)                   # a lock of hair down to the shirt
    cv2.line(before, pixel(0.40, 2.55), pixel(0.40, 2.95), BLACK, 1)                      # and a single hair next to it
    x, y = pixel(0.40, 2.75)
    painter, overlooks_single_hairs = Watcher(), lambda photo: finder_of_clothes(cv2.medianBlur(photo, 5))
    after, report = PhotoHair(overlooks_single_hairs, painter).change(before, HEAD, "Buzz Cut")
    assert before[y, x].max() < 105 and report["took_off_old_hair"]
    assert not painter.areas[0][y, x], "the image model may invent something here"
    assert np.abs(after[y, x].astype(int) - SHIRT).max() < 12


def test_the_pattern_of_a_shirt_is_not_taken_for_single_hairs():
    before, shirt, visible = dressed("Bob Cut")
    x, y = HEAD.to_head(*np.meshgrid(np.arange(W), np.arange(H)))
    stripes = shirt & (before.max(axis=2) > 105) & (np.arange(W)[None] % 12 == 0)
    before[stripes] = BLACK
    cv2.rectangle(before, pixel(0.75, 1.2), pixel(1.2, 2.5), BLACK, -1)
    near_the_lock = stripes & visible & (np.abs(x - 0.98) < 0.70) & (np.abs(x - 0.98) > 0.45) & (y > 2.3)
    overlooks_thin_lines = lambda photo: finder_of_clothes(cv2.medianBlur(photo, 5))
    after, report = PhotoHair(overlooks_thin_lines, Painter()).change(before, HEAD, "Buzz Cut")
    assert report["took_off_old_hair"] and near_the_lock.sum() > 30
    assert np.array_equal(after[near_the_lock], before[near_the_lock])


def test_no_faint_lines_appear_on_a_plain_wall():
    class Doodler(Painter):
        def __call__(self, picture, mask, prompt, *settings):
            painted = super().__call__(picture, mask, prompt, *settings)
            if prompt == NO_HAIR:
                line = np.zeros((H, W), np.uint8)
                cv2.line(line, pixel(1.2, -1.2), pixel(1.2, -0.7), 1, 2)
                painted[line > 0] = painted[line > 0].astype(int) - 30
            return painted

    clean = PhotoHair(finder, Painter()).change(person("Long Wavy"), HEAD, "Buzz Cut")[0].astype(int)
    doodled = PhotoHair(finder, Doodler()).change(person("Long Wavy"), HEAD, "Buzz Cut")[0].astype(int)
    x, y = pixel(1.2, -0.95)
    assert np.abs(doodled - clean)[y - 8:y + 9, x - 1:x + 2].max() < 12        # of the 30 it was painted with


def test_the_wall_beside_the_skin_does_not_glow():
    wall = np.broadcast_to(np.arange(200) < 100, (120, 200))
    picture = np.where(wall[..., None], np.uint8([196, 204, 200]), np.uint8([150, 95, 70]))
    painted = np.broadcast_to(np.arange(200) > 40, (120, 200))
    calmed = calm_wall(picture, picture, painted, wall & ~painted, wall, 80)
    assert np.abs(calmed[:, 45:100].astype(int) - picture[:, 45:100]).max() < 3, "skin colour leaks onto the wall"


def test_the_outline_given_to_the_image_model_has_no_notches():
    photo = person("Bob Cut")
    for y in (-0.55, 0.45):                                                              # two wisps of hair
        cv2.rectangle(photo, pixel(1.0, y), pixel(2.2, y + 0.12), BLACK, -1)
    painter = Watcher()
    PhotoHair(finder, painter).change(photo, HEAD, "Buzz Cut")
    x, y = pixel(2.0, 0.0)
    assert painter.areas[0][y, x]


def test_a_result_with_bare_skin_instead_of_clothes_is_thrown_away():
    class Undresser(Painter):
        def __call__(self, picture, mask, prompt, *settings):
            painted = super().__call__(picture, mask, prompt, *settings)
            if prompt == NO_HAIR:
                low = mask & (np.arange(len(mask))[:, None] > 0.62 * len(mask))
                painted[low] = SKIN if len(self.jobs) == 1 else SHIRT                       # wrong at first, then right
            return painted

    before, shirt, _ = dressed("Long Wavy")
    painter = Undresser()
    after, report = PhotoHair(finder_of_clothes, painter).change(before, HEAD, "Buzz Cut")
    was_hidden = shirt & (before.max(axis=2) < 105)
    red_minus_green = after[was_hidden][:, 0].astype(int) - after[was_hidden][:, 1]
    assert painter.jobs[:2] == ["take off", "take off"] and report["bare_skin"] < 0.1
    assert (red_minus_green < 0).mean() > 0.9, "skin is showing where the shirt was"


def test_a_hat_is_left_alone():
    def sees_a_hat(photo):
        chances = finder(photo)
        rows = np.arange(photo.shape[0])[:, None] < HEAD.eyes[1] - 0.8 * HEAD.unit
        chances[np.broadcast_to(rows, photo.shape[:2])] = np.eye(6, dtype=np.float32)[CLOTHES]
        return chances
    photo, painter = person("Buzz Cut"), Painter()
    after, report = PhotoHair(sees_a_hat, painter).change(photo, HEAD, "Undercut")
    assert report["head_covered"] and np.array_equal(after, photo) and not painter.jobs


# ---- The person's own hair, for the image model to look at ----

@pytest.mark.parametrize("old, style", [("Long Wavy", "Buzz Cut"), ("Buzz Cut", "Bob Cut"), ("Curly Afro", "Undercut")])
def test_new_hair_is_painted_while_looking_at_the_persons_own_hair_and_nothing_else(old, style):
    before = person(old)
    _, _, painter = change(before, style)
    for job, seen in zip(painter.jobs, painter.seen_hair):
        assert (seen is None) == (job == "take off")
    seen = painter.seen_hair[-1]
    assert seen.where.shape == seen.photo.shape[:2] and seen.where.sum() > 0.1 * HEAD.unit ** 2
    assert (seen.photo[seen.where].max(axis=1) < 105).mean() > 0.98, "it can see something that is not hair"


def test_a_style_with_its_own_pattern_gets_its_shape_before_the_old_hair_is_looked_at():
    seen = {style: change(person("Buzz Cut"), style)[2].seen_hair[-1] for style in ("Long Straight", "Cornrows", "Undercut", "Bob Cut")}
    assert [seen[style].from_the_start for style in seen] == [False, False, True, True]


def test_the_hair_it_looks_at_already_has_the_chosen_colour():
    before = person("Long Wavy")
    own, blonde = (change(before, "Bob Cut", look)[2].seen_hair[-1] for look in (None, COLOURS["Blonde"]))
    colour = lambda seen: to_lab(seen.photo)[seen.where].mean(axis=0)
    assert np.array_equal(own.where, blonde.where)
    assert colour(blonde)[0] > colour(own)[0] + 20 and colour(blonde)[2] > colour(own)[2] + 10
    not_hair = ~grow(own.photo.max(axis=2) < 105, 12)
    assert not_hair.sum() > 5000 and np.array_equal(own.photo[not_hair], blonde.photo[not_hair]), "only the hair may change colour"


def test_a_bald_person_has_no_hair_to_look_at():
    _, _, painter = change(person(), "Undercut")
    assert painter.seen_hair == [None]


# ---- Colour ----

def lock_of_hair(rgb, spread=0.35) -> np.ndarray:
    """A patch of hair with shadows and highlights."""
    light = np.linspace(1 - spread, 1 + spread, 120)[None, :, None] * np.ones((120, 1, 1))
    return np.clip(np.array(rgb) * light, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("rgb, words", [
    ((38, 34, 32), "jet black"), ((74, 50, 38), "dark brown"), ((205, 165, 105), "golden blonde"),
    ((170, 84, 44), "natural ginger red"), ((176, 174, 172), "silver grey"), ((232, 230, 224), "snow white")])
def test_hair_colours_get_the_right_name(rgb, words):
    assert read_look(lock_of_hair(rgb), np.ones((120, 120), bool)).words == words


def test_white_hair_keeps_white_highlights_when_its_shadows_are_warm():
    """Each brightness has its own colour. The strongest colour does not belong to the brightest hair."""
    light = np.tile(np.linspace(60, 235, 120)[None, :, None], (120, 1, 1))
    warm = np.clip(1 - light / 170, 0, 1) * np.array([18, 0, -50])                      # only in the shadows
    hair, everywhere = np.clip(light + warm, 0, 255).astype(np.uint8), np.ones((120, 120), bool)
    look = read_look(hair, everywhere)
    assert look.levels[0, 2] > 12 and np.abs(look.levels[-3:, 1:]).max() < 2
    repainted = give_look(lock_of_hair((190, 190, 190), 0.25), everywhere, everywhere.astype(np.float32), look, grain=3)
    assert np.abs(to_lab(repainted)[:, 100:, 1:]).max() < 4, "the highlights turned yellow"


def test_too_little_hair_has_no_colour():
    assert read_look(person(), np.zeros((H, W), bool)) is None


def test_new_hair_moves_to_the_persons_own_colour():
    own = read_look(lock_of_hair((42, 36, 33)), np.ones((120, 120), bool))
    painted, everywhere = lock_of_hair((120, 78, 48)), np.ones((120, 120), bool)
    matched = give_look(painted, everywhere, everywhere.astype(np.float32), own, grain=3)
    distance = lambda picture: np.linalg.norm(to_lab(picture).reshape(-1, 3).mean(axis=0) - own.levels.mean(axis=0))
    assert distance(matched) < 0.6 * distance(painted)


# ---- The app ----

def process(photo, **choice):
    png = io.BytesIO()
    Image.fromarray(photo).save(png, "PNG")
    reply = server.app.test_client().post("/process", data={"image": (io.BytesIO(png.getvalue()), "me.png"), **choice})
    return reply.status_code, reply.get_json()


def picture(reply) -> np.ndarray:
    import base64
    return np.array(Image.open(io.BytesIO(base64.b64decode(reply["result_image"].split(",")[1]))).convert("RGB"))


def test_the_page_is_told_what_it_can_offer():
    options = server.app.test_client().get("/options").get_json()
    assert options["styles"][0] == server.RECOMMENDED and set(CATALOG) < set(options["styles"])
    assert options["colours"][0] == {"name": server.OWN_COLOUR, "sample": None}
    assert [c["name"] for c in options["colours"][1:]] == list(COLOURS)


def test_a_chosen_hairstyle_and_colour_are_used_without_photo_mode():
    code, reply = process(person(), style="Long Straight", colour="Blonde")
    assert code == 200 and reply["method"] == "drawn" and (reply["hairstyle"], reply["colour"]) == ("Long Straight", "Blonde")
    x, y = (int(v) for v in HEAD.to_photo(1.25, 0.9))
    r, g, b = picture(reply)[y - 7:y + 8, x - 7:x + 8].reshape(-1, 3).mean(axis=0)
    assert r > g > b and r > 95, f"({r:.0f}, {g:.0f}, {b:.0f}) is not blonde"


def test_photo_mode_is_used_when_it_is_there(monkeypatch):
    monkeypatch.setattr(server, "photo_hair", PhotoHair(finder, Painter()))
    code, reply = process(person("Long Wavy"), style="Buzz Cut")
    assert code == 200 and reply["method"] == "photo"
    assert dark(picture(reply), 1.4, 2.2) < 0.05


@pytest.mark.parametrize("choice", [{"style": "Beehive"}, {"colour": "Plaid"}])
def test_unknown_choices_are_refused(choice):
    code, reply = process(person(), **choice)
    assert code == 400 and not reply["success"]


def test_nothing_is_changed_when_there_is_no_face():
    wall = np.full((300, 400, 3), (40, 90, 160), np.uint8)
    _, reply = process(wall, style="Undercut")
    assert reply["method"] == "none" and not reply["face_found"] and np.array_equal(picture(reply), wall)


def test_colours_are_corrected_on_each_material_by_itself():
    """The image model painted the wall too dark and the skin right. Only the wall may become lighter."""
    kinds = np.zeros((60, 90, 6), np.float32)
    kinds[:, :30, BACKGROUND] = kinds[:, 30:60, HAIR] = kinds[:, 60:, FACE] = 1
    photo = np.where(kinds[..., FACE:FACE + 1] > 0, np.uint8([200, 150, 120]), np.uint8([120, 100, 90]))
    painted = photo.copy()
    painted[:, :30] -= 30
    known = np.zeros((60, 90), bool)
    known[:20] = True                                   # the upper part of the photo can be compared
    corrected = even_out(painted, photo, known, 12, kinds, kinds)
    assert np.abs(corrected[18:24, 5:18] - photo[18:24, 5:18]).max() < 5
    assert np.array_equal(corrected[:, 30:60], painted[:, 30:60]), "hair gets its colour from the person's own hair"
    assert np.abs(corrected[:, 60:] - photo[:, 60:]).max() < 1


def test_painted_skin_takes_the_tone_of_the_skin_right_beside_it():
    kinds = np.zeros((60, 120, 6), np.float32)
    kinds[..., FACE] = 1
    photo = np.full((60, 120, 3), (200, 150, 120), np.uint8)
    painted = photo.copy()
    painted[:, 50:] = (196, 128, 90)                    # too orange, but only from just before the edge of the known part
    known = np.broadcast_to(np.arange(120) < 60, (60, 120))
    corrected = even_out(painted, photo, known, 24, kinds, kinds)
    assert np.abs(corrected[:, 64:75] - photo[:, 64:75]).max() < 8


def test_no_bald_spot_is_left_at_the_back_of_a_turned_head():
    x, y = HEAD.to_head(*np.meshgrid(np.arange(W), np.arange(H)))
    back_of_the_head = np.hypot((x + 1.0) / 0.95, (y + 0.75) / 0.95) < 1                 # further out than in a head seen from the front
    skin = person()[int(HEAD.to_photo(0, -0.7)[1]), int(HEAD.to_photo(0, -0.7)[0])]

    class PaintsTurnedHead(Painter):
        def __call__(self, picture, mask, prompt, *settings):
            painted = super().__call__(picture, mask, prompt, *settings)
            if prompt == NO_HAIR:
                painted[mask & back_of_the_head] = skin
            return painted

    hairdresser = PhotoHair(finder, PaintsTurnedHead())
    after, _ = hairdresser.change(person("Long Wavy"), HEAD, "Undercut")
    was_hair = person("Long Wavy").max(axis=2) < 105
    spot = back_of_the_head & ~grow(~was_hair, 0.1 * HEAD.unit) & (y < -0.5) & (y > -1.3) & (x < -1.15)
    is_skin = lambda photo: np.abs(photo[spot].astype(int) - skin).max(axis=1) < 25
    assert spot.sum() > 200 and is_skin(hairdresser._bare[2]).mean() > 0.8, "this test needs a visible back of the head"
    assert is_skin(after).mean() < 0.15


def test_growing_a_mask_works_in_every_direction():
    dot = np.zeros((21, 21), bool)
    dot[10, 10] = True
    assert grow(dot, 3).sum() > 20 and grow(dot, 3)[10, 7] and grow(dot, 3)[13, 10] and not grow(dot, 3)[10, 5]
