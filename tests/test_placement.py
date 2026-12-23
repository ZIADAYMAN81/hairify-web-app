"""The hairstyle has to sit on the head and leave the face visible, wherever the person is in the photo."""
import base64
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
os.chdir(ROOT)  # server.py reads its data folder from the project root

import server
from core.face_detector import detect_face
from core.hair_color import DARK_BROWN, natural_hair_color
from core.hair_renderer import alpha_composite, place_hair
from core.landmark_finder import find_landmarks
from hairstyles.style_catalog import ALL_STYLES, CATALOG
from mannequin import EYES, UNIT, mannequin

# NASA portrait of Eileen Collins, public domain, used to check that a real face is found. Only the hair is
# looked at: her photo is never changed. The points were marked with an independent face detector.
PHOTO = os.path.join("tests", "data", "astronaut.jpg")
FACE_POINTS = [(204, 101), (247, 103), (224, 129), (203, 139), (245, 141)]   # eyes, nose, corners of the mouth
TOP_OF_HEAD = (225, 53)


def rgba(rgb) -> np.ndarray:
    return np.array(Image.fromarray(np.asarray(rgb)).convert("RGBA"))


def portrait() -> np.ndarray:
    return np.array(Image.open(PHOTO).convert("RGB"))


def solid_at(hair: np.ndarray, point) -> float:
    """How solid the hair is around a point, 0 to 1."""
    x, y = (int(round(v)) for v in point)
    return float(hair[y - 2:y + 3, x - 2:x + 3, 3].mean() / 255)


def check(hair: np.ndarray, move=lambda p: p) -> None:
    assert max(solid_at(hair, move(p)) for p in FACE_POINTS) < 0.1, "the hairstyle covers the face"
    assert solid_at(hair, move(TOP_OF_HEAD)) > 0.6, "there is no hair on top of the head"


def test_the_face_stays_visible_and_the_hair_is_on_the_head():
    hair, _, found = server.fit_hairstyle(rgba(portrait()), "straight")
    assert found["face_found"]
    check(hair)


@pytest.mark.parametrize("degrees", [-28, 28])
def test_the_hair_tilts_with_the_head(degrees):
    photo = portrait()
    M = cv2.getRotationMatrix2D((256, 256), -degrees, 1)
    photo = cv2.warpAffine(photo, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    hair, landmarks, found = server.fit_hairstyle(rgba(photo), "straight")
    assert found["face_found"] and abs(landmarks.tilt - degrees) < 8
    check(hair, move=lambda p: M @ (*p, 1))


@pytest.mark.parametrize("left, top, size", [(0, 0, 900), (560, 300, 420), (90, 420, 300)])
def test_the_hair_follows_the_person_around_the_photo(left, top, size):
    room = np.full((900, 1100, 3), (225, 205, 180), np.uint8)       # a warm wall, which used to be taken for skin
    room[top:top + size, left:left + size] = cv2.resize(portrait(), (size, size), interpolation=cv2.INTER_AREA)
    hair, _, _ = server.fit_hairstyle(rgba(room), "straight")
    check(hair, move=lambda p: (left + p[0] * size / 512, top + p[1] * size / 512))


def test_phone_photos_are_turned_the_right_way_up(tmp_path):
    """Phones often save the picture sideways, with a note saying how to turn it."""
    note = Image.Exif()
    note[0x0112] = 6  # "turn a quarter clockwise to view"
    path = tmp_path / "phone.jpg"
    Image.fromarray(portrait()).rotate(90, expand=True).save(path, quality=92, exif=note)
    check(server.fit_hairstyle(np.array(server.open_photo(path).convert("RGBA")), "straight")[0])


@pytest.mark.parametrize("style", ALL_STYLES, ids=lambda s: s.name)
def test_every_hairstyle_leaves_the_face_free(style):
    photo = rgba(portrait())
    hair = place_hair(style.generate_overlay(320, 416), find_landmarks(detect_face(photo)), photo.shape[1::-1])
    check(hair)


def test_a_photo_without_a_face_is_reported():
    assert server.fit_hairstyle(rgba(np.full((300, 400, 3), (40, 90, 160), np.uint8)), "wavy")[2]["face_found"] is False


def test_the_whole_app_on_a_mannequin():
    before = mannequin()
    png = io.BytesIO()
    Image.fromarray(before).save(png, "PNG")
    reply = server.app.test_client().post("/process", data={"image": (io.BytesIO(png.getvalue()), "me.png")}).get_json()
    assert reply["success"] and reply["face_found"], reply
    after = np.array(Image.open(io.BytesIO(base64.b64decode(reply["result_image"].split(",")[1]))).convert("RGB"))
    assert after.shape == before.shape
    change = np.abs(after.astype(int) - before).mean(axis=2)
    patch = lambda x, y: change[y - 4:y + 5, x - 4:x + 5].mean()
    for dx, dy in ((-0.5, 0), (0.5, 0), (0, 0.6), (0, 1.0)):        # eyes, nose, mouth
        assert patch(int(EYES[0] + dx * UNIT), int(EYES[1] + dy * UNIT)) < 15, "the hairstyle covers the face"
    assert patch(EYES[0], int(EYES[1] - 1.35 * UNIT)) > 40, "there is no hair on top of the head"


@pytest.mark.parametrize("skin", [(236, 200, 176), (214, 170, 142), (96, 66, 50)])
@pytest.mark.parametrize("color", [(44, 38, 35), (112, 74, 46)])
def test_new_hair_takes_the_colour_of_the_persons_own_hair(skin, color):
    person = rgba(mannequin(skin=skin))
    head = find_landmarks(detect_face(person))
    person = alpha_composite(person, place_hair(CATALOG["Long Wavy"].generate_overlay(640, 832, color=color), head, person.shape[1::-1]))
    read = np.array(natural_hair_color(person, head), float)
    assert np.abs(read / read.sum() - np.array(color) / sum(color)).max() < 0.06, f"read {read}, expected {color}"
    assert 0.35 < read.sum() / sum(color) < 1.6


def test_a_shaved_head_gets_dark_brown_hair():
    person = rgba(mannequin())
    assert natural_hair_color(person, find_landmarks(detect_face(person))) == DARK_BROWN
