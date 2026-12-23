"""
photo_hair.py — Change the hair in a photo so that it still looks like a photo.

Like at the hairdresser's, in two steps:
  1. Take off    When the old hair is bigger than the new style, it is removed first: the image model paints
                 the head, neck, clothes and background that were behind it.
  2. Put on      A drawing of the new style (hairstyles/) shows where hair goes. While the image model paints it,
                 it looks at the person's own hair in the photo and takes over its texture, so that the new hair
                 does not look like someone else's.

The face is never repainted: its pixels come straight from the photo, except where hair was lying on it.
Every result is checked, and painted again when old hair is left or the new hair did not come out.

All positions are in head coordinates: the origin is between the eyes, and 1 is the distance from the eyes
to the mouth.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from core.hair_finder import BACKGROUND, BODY, CLOTHES, FACE, HAIR, OTHER
from core.hair_look import HairLook, by_lightness, distance, give_look, read_look, to_lab, to_rgb
from core.hair_renderer import place_hair
from core.image_model import OwnHair
from core.landmark_finder import LandmarkResult
from hairstyles.strands import HEIGHT, LEFT, TOP, WIDTH
from hairstyles.style_catalog import CATALOG

DESCRIPTIONS = {
    "Bob Cut": "a chin-length bob haircut",
    "Pixie Cut": "a short textured pixie haircut with a side-swept fringe",
    "Loose Curls": "big loose curly hair, defined curls, shoulder length",
    "Curly Afro": "an afro, natural coily hair texture",
    "Long Straight": "long straight hair with a centre parting, falling over the shoulders",
    "Long Wavy": "long loose wavy hair falling over the shoulders",
    "Man Bun": "hair pulled back tightly into a small bun on top of the head",
    "Undercut": "a modern undercut, medium length textured hair on top brushed back, short faded sides",
    "Mohawk": "a short mohawk haircut, a strip of textured hair standing up along the middle, faded sides",
    "Cornrows": "neat cornrow braids",
    "Buzz Cut": "a buzz cut, hair clipped to a few millimetres, even all over the head",
}
_LOOK = "natural hair texture, soft light, realistic, fine detail"
_NOT = "cartoon, drawing, painting, 3d render, cgi, wig, hat, headband, hand, phone, text, plastic, blurry, deformed, earrings"
NOT_IN_HAIR = _NOT + ", jewelry, hair clip, pomade, highlights, two-tone hair, hdr, oversharpened, glossy, airbrushed"
NO_HAIR = ("RAW photo, natural portrait photo of a completely bald, fully dressed person, clean shaven head, smooth natural skin, "
           "the same clothes and background continue where the hair was, soft light, realistic")
NOT_WITHOUT_HAIR = ("hair, long hair, wig, stubble on head, bare shoulders, bare chest, cleavage, nude, scarf, hood, hat, pillow, chair, "
                    "headrest, hand, fingers, phone, text, watermark, tattoo, scars, cartoon, 3d render, blurry, deformed, earrings")

SHORT = {"Pixie Cut", "Man Bun", "Undercut", "Mohawk", "Cornrows", "Buzz Cut"}
LENGTH_STAYS = {"Man Bun", "Cornrows"}      # the hair is tied up or braided, not cut
COVERS_FOREHEAD = {"Pixie Cut"}
AVOID = {"Buzz Cut": "fringe, bangs, long hair, curls, "}
OWN_PATTERN = {"Long Straight", "Long Wavy", "Loose Curls", "Curly Afro", "Cornrows", "Mohawk"}      # not that of the old hair, only its texture
MOSTLY_SHAPE = {"Buzz Cut", "Mohawk"}       # follow the strands of the drawing too, and the texture of the own hair less closely
ENOUGH = dict.fromkeys(("Undercut", "Man Bun", "Cornrows", "Mohawk", "Buzz Cut", "Long Straight"), 0.28)      # share of the drawing that has to come out as hair; others 0.45
DEFAULT_LOOK = HairLook(np.linspace((8, 2, 2), (36, 8, 13), 9), "dark brown", (62, 42, 31))
TRIES = 3
# What lies this close to the old hair is painted again, because hair and shadow lie on it
FOREHEAD_STRIP, CHEEK_STRIP, CLOTHES_STRIP = 0.20, 0.08, 0.15

Paint = Callable[..., np.ndarray]     # see ImageModel.__call__
Box = Tuple[int, int, int, int]       # left, top, right, bottom


# ---------------------------------------------------------------------------
# Small tools for masks
# ---------------------------------------------------------------------------

def _disc(radius: float) -> np.ndarray:
    size = 2 * max(1, int(round(radius))) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def grow(mask: np.ndarray, radius: float) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _disc(radius)).astype(bool)


def shrink(mask: np.ndarray, radius: float) -> np.ndarray:
    return cv2.erode(mask.astype(np.uint8), _disc(radius)).astype(bool)


def fill_notches(mask: np.ndarray, radius: float) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _disc(radius)).astype(bool)


def soften(mask: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(sigma, 0.3))


def away_from(mask: np.ndarray, width: float) -> np.ndarray:
    """Exactly 0 on the mask, rising to 1 at this distance from it."""
    return np.clip(cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) / width, 0, 1)


def touching(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The connected parts of a mask that reach the seed."""
    count, parts = cv2.connectedComponents(mask.astype(np.uint8))
    hit = np.unique(parts[seed & mask])
    return np.isin(parts, hit[hit > 0])


def follow_edges(mask: np.ndarray, picture: np.ndarray, radius: int, smooth: float = 4e-4) -> np.ndarray:
    """Guided filter: a coarse mask takes on the fine edges of the picture."""
    guide = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    mean = lambda v: cv2.blur(v, (2 * radius + 1, 2 * radius + 1))
    mg, mm = mean(guide), mean(mask)
    a = (mean(guide * mask) - mg * mm) / (mean(guide * guide) - mg * mg + smooth)
    return np.clip(mean(a) * guide + mean(mm - a * mg), 0, 1)


def spread(picture: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Every pixel gets the average colour of the known pixels around it, or of those further away if there are none."""
    h, w = known.shape
    step = max(1, int(sigma / 6))                                   # such soft colours can be worked out on a small copy
    size = (max(1, w // step), max(1, h // step))
    share = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    total = cv2.resize(picture * known[..., None].astype(np.float32), size, interpolation=cv2.INTER_AREA)
    colour = np.zeros_like(total)
    for s in (6 * sigma, sigma):                                    # first from far away, then from nearby where possible
        weight = cv2.GaussianBlur(share, (0, 0), s / step) + 1e-6
        around = cv2.GaussianBlur(total, (0, 0), s / step) / weight[..., None]
        trust = 1.0 if s > sigma else np.clip(weight * 20, 0, 1)[..., None]
        colour += (around - colour) * trust
    return cv2.resize(colour, (w, h), interpolation=cv2.INTER_LINEAR)


def from_the_border(values: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Every pixel gets the value of the known pixel nearest to it, smoothed over this distance."""
    share = soften(known, sigma)[..., None]
    smooth = cv2.GaussianBlur(values * known[..., None].astype(np.float32), (0, 0), sigma) / np.maximum(share, 1e-3)
    _, nearest = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of_pixel = np.zeros((nearest.max() + 1, values.shape[2]), np.float32)
    of_pixel[nearest[known]] = smooth[known]
    return cv2.GaussianBlur(of_pixel[nearest], (0, 0), sigma)


# ---------------------------------------------------------------------------
# What is where in the photo
# ---------------------------------------------------------------------------

@dataclass
class View:
    """A part of the photo around the head, with what the hair finder sees in it."""
    box: Box
    photo: np.ndarray       # (H, W, 3)
    chances: np.ndarray     # (H, W, 6)
    x: np.ndarray           # head coordinates of every pixel
    y: np.ndarray
    unit: float
    dyed: Optional[np.ndarray] = None       # for the whole photo, see dyed_hair

    @property
    def oval(self) -> np.ndarray:
        """Roughly the face, from the top of the forehead to the chin."""
        return np.hypot(self.x / 0.98, (self.y - 0.35) / np.where(self.y < 0.35, 1.30, 1.45)) < 1

    @property
    def beard(self) -> np.ndarray:
        """Where hair is a beard or eyebrows, not a hairstyle."""
        beard = self.oval & (self.y > -0.25)
        if self.has_long_beard:
            beard |= (np.abs(self.x) < 0.80) & (self.y > 0.90) & (self.y < 4.5)
        return beard

    @property
    def skin(self) -> np.ndarray:
        return (self.chances[..., FACE] > 0.5) & self.oval

    @property
    def face(self) -> np.ndarray:
        """Skin and beard, without the background next to the jaw."""
        return self.skin | (self.beard & (np.abs(self.x) < 0.80) & (self.chances[..., BACKGROUND] < 0.4))

    def bald_head(self, had_hair: np.ndarray) -> np.ndarray:
        """
        The scalp of a head whose hair was taken off. The finder may take a shiny top for clothes, so: all that is not wall.
        In a head that is turned to the side, the back is further out than usual. It is where hair was before.
        """
        skull = (np.hypot(self.x / 1.25, (self.y + 0.3) / 1.85) < 1) & (self.y < -0.4)
        back = had_hair & (self.y < -0.25)
        head = (skull | back) & (self.chances[..., BACKGROUND] < 0.5)
        return head & touching(head, self.skin)

    @property
    def eyes_nose_mouth(self) -> np.ndarray:
        """Never repainted, even with hair on them."""
        eyes = np.hypot((np.abs(self.x) - 0.51) / 0.27, self.y / 0.15) < 1
        nose = np.hypot(self.x / 0.25, (self.y - 0.38) / 0.40) < 1
        mouth = np.hypot(self.x / 0.42, (self.y - 1.10) / 0.24) < 1
        return eyes | nose | mouth

    @cached_property
    def has_beard(self) -> bool:
        """Beard hairs are as thin and dark as loose strands, so on a beard the two cannot be told apart."""
        chin = (np.abs(self.x) < 0.40) & (self.y > 1.35) & (self.y < 1.65)
        hairs = self._thin_and_dark(0.05) > 9
        sides = [chin & (self.x < 0), chin & (self.x >= 0)]         # a lock of hair would only cover one side
        return all(side.any() and hairs[side].mean() > 0.15 for side in sides)

    @cached_property
    def has_long_beard(self) -> bool:
        """It hides the neck and the collar. The finder takes the middle of such a beard for face, and its sides for hair."""
        below_chin = (np.abs(self.x) < 0.40) & (self.y > 1.80) & (self.y < 2.60)
        if not self.has_beard or not below_chin.any():
            return False
        return bool((self.chances[below_chin].argmax(axis=1) == FACE).mean() > 0.6)

    def same_beard_as(self, other: "View") -> "View":
        """What was found out about the beard should not depend on how the photo is cut."""
        self.has_beard, self.has_long_beard = other.has_beard, other.has_long_beard
        return self

    def _thin_and_dark(self, width: float) -> np.ndarray:
        """How much darker each pixel is than the skin on both sides of it."""
        lightness = cv2.cvtColor(self.photo, cv2.COLOR_RGB2LAB)[..., 0]
        return cv2.morphologyEx(lightness, cv2.MORPH_BLACKHAT, _disc(width * self.unit))

    def hair(self, at_least: float) -> np.ndarray:
        """The hairstyle of this person: no beard, and nobody else's hair. Braids may come from behind the neck."""
        hair = (self.chances[..., HAIR] > at_least) & ~self.beard
        head_and_neck = np.hypot(self.x / 1.4, (self.y - 0.2) / 2.1) < 1
        return hair & touching(grow(hair, 0.05 * self.unit), head_and_neck)

    def hair_on_face(self) -> np.ndarray:
        """Locks and single strands of the hairstyle that lie on the face."""
        locks = self.chances[..., HAIR] > 0.30
        strands = (self._thin_and_dark(0.08) > 14) & grow(self.chances[..., HAIR] > 0.08, 0.05 * self.unit)      # not wrinkles
        glasses = grow(self.chances[..., OTHER] > 0.25, 0.04 * self.unit)
        if self.has_beard:
            strands &= self.y < 0.45                                # further down they are beard hairs
        if self.has_long_beard:
            locks &= self.y < 0.45
        features = self.eyes_nose_mouth
        brows = (self.y > -0.42) & (self.y < -0.14) & (np.abs(self.x) < 0.95)
        lying = (strands | locks) & self.oval & ~glasses & ~features
        lying &= ~brows | self.fringe_reaches_brows()
        return lying & touching(grow(lying | self.hair(0.35), 0.03 * self.unit), self.hair(0.35))

    def head_is_covered(self) -> bool:
        """A hat, a headscarf or a hood where the hair should be."""
        cloth = self.chances[..., CLOTHES] + self.chances[..., OTHER] > 0.5
        for top, bottom in ((-1.90, -1.10), (-2.30, -1.60)):        # where the hair is, and just above it for a hood
            above = (np.abs(self.x) < 0.6) & (self.y > top) & (self.y < bottom)
            if above.any() and cloth[above].mean() > 0.3:
                return True
        return False

    def fringe_reaches_brows(self) -> bool:
        above = (np.abs(self.x) < 0.70) & (self.y > -0.62) & (self.y < -0.42)
        return bool((self.chances[..., HAIR][above] > 0.3).mean() > 0.15) if above.any() else False


def look_at(photo: np.ndarray, head: LandmarkResult, finder, box: Box, dyed: Optional[np.ndarray] = None) -> View:
    left, top, right, bottom = box
    part = photo[top:bottom, left:right].copy()
    ys, xs = np.mgrid[top:bottom, left:right]
    x, y = head.to_head(xs, ys)
    chances = finder(part)
    if dyed is not None:                                            # in every view, because the finder may change its mind
        chances[dyed[top:bottom, left:right]] = np.eye(chances.shape[2], dtype=chances.dtype)[HAIR]
    return View(box, part, chances, x, y, head.unit, dyed)


def dyed_hair(photo: np.ndarray, head: LandmarkResult, view: View, finder) -> Optional[np.ndarray]:
    """
    Hair on the head that the finder takes for cloth or a thing, as a map of the whole photo: it hardly knows dyed, frizzy hair.
    To paint a headscarf or a kippah away would be worse than to leave dyed hair alone, so three signs have to agree:
      - There is hair above it, because a hat is the topmost thing on a head.
      - It is scattered, and not one piece.
      - The finder knows it as hair in a second look, close up and in plain brown.
    """
    u, (left, top, right, bottom) = view.unit, view.box
    on_head = (view.chances[..., CLOTHES] + view.chances[..., OTHER] > 0.5) & (np.hypot(view.x / 2.4, (view.y + 0.5) / 2.6) < 1) & (view.y < -0.2)
    if (on_head & (view.y < -0.9)).sum() < 0.02 * u ** 2:
        return None
    hair = (view.chances[..., HAIR] > 0.5) & ~view.beard
    under_hair = hair.any(axis=0) & (hair.argmax(axis=0) < on_head.argmax(axis=0) - 0.04 * u)
    outline = cv2.convexHull(cv2.findNonZero(on_head.astype(np.uint8)))
    if under_hair[on_head.any(axis=0)].mean() < 0.8 or on_head.sum() > 0.75 * cv2.contourArea(outline):
        return None

    dyed = np.zeros(photo.shape[:2], bool)
    dyed[top:bottom, left:right] = on_head
    close = box_around(head, photo.shape, -2.6, -3.0, 2.6, 1.6)
    part, here = (whole[close[1]:close[3], close[0]:close[2]] for whole in (photo, dyed))
    light = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1
    brown = np.array(DEFAULT_LOOK.rgb) * np.clip(light / np.median(light[here]), 0, 3)[..., None]
    matte = soften(here, 0.04 * u)[..., None]
    recognised = finder(np.clip(brown * matte + part * (1 - matte), 0, 255).astype(np.uint8))[..., HAIR][here] > 0.5
    if recognised.mean() < 0.5:
        return None
    lower = (view.chances[..., OTHER] > 0.5) & ~view.oval & (view.y < 3.0)      # dyed ends hang down further
    dyed[top:bottom, left:right] = (on_head | lower) & touching(grow(on_head | lower | hair, 0.05 * u), on_head)
    return dyed


def left_after_cutting(view: View, hair: np.ndarray, style: str) -> np.ndarray:
    """The part of the hair that shows the colour of the new style. When dyed hair is cut short, only its roots are left."""
    if view.dyed is None or style not in SHORT - LENGTH_STAYS:
        return hair
    left, top, right, bottom = view.box
    roots = hair & ~view.dyed[top:bottom, left:right]
    return roots if roots.sum() > 0.3 * hair.sum() else hair


def look_closer(view: View, finder, parts: int = 3) -> None:
    """Look again at overlapping parts of the view, twice as large, to see thin strands as well."""
    h, w = view.photo.shape[:2]
    chance = view.chances[..., HAIR]
    for top in np.linspace(0, h - h // 2, parts).astype(int):
        for left in np.linspace(0, w - w // 2, parts).astype(int):
            part = np.s_[top:top + h // 2, left:left + w // 2]
            chance[part] = np.maximum(chance[part], finder(view.photo[part].copy())[..., HAIR])


def loose_ends(view: View, hair: np.ndarray) -> np.ndarray:
    """Tips of locks that the finder took for background: they hang on the hair and stand out from a plain wall."""
    u = view.unit
    clothes = grow(view.chances[..., CLOTHES] > 0.5, 0.05 * u)      # their outline stands out from the wall as well
    wall = (view.chances[..., BACKGROUND] > 0.5) & ~hair & ~view.oval & ~clothes
    if not hair.any() or not wall.any():
        return np.zeros_like(hair)
    lab = cv2.cvtColor(view.photo.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    difference = np.linalg.norm(lab - spread(lab, wall & ~grow(hair, 0.06 * u), 0.40 * u), axis=2)
    around = wall & grow(hair, 1.2 * u)
    if not around.any():
        return np.zeros_like(hair)
    ends = around & (difference > max(12, 6 * np.median(difference[around])))
    return ends & touching(grow(ends, 0.03 * u) | hair, hair)


def hair_on_clothes(view: View, hair: np.ndarray) -> np.ndarray:
    """Single hairs lying on clothes or shoulders, next to the hairstyle: thin lines in the colour of the hair."""
    u = view.unit
    cloth = (view.chances[..., CLOTHES] + view.chances[..., BODY] > 0.5) & ~hair & ~view.oval
    near = cloth & grow(hair, 0.50 * u)
    clean = cloth & ~grow(hair, 0.15 * u)
    if hair.sum() < 100 or clean.sum() < 100 or not near.any():
        return np.zeros_like(hair)
    lab = cv2.cvtColor(view.photo.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    smooth = cv2.medianBlur(view.photo, 2 * max(1, int(0.07 * u)) + 1)
    smooth = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)      # the cloth without thin lines
    to_hair = np.median(lab[hair], axis=0) - smooth
    length = np.linalg.norm(to_hair, axis=2) + 1e-3
    towards_hair = ((lab - smooth) * to_hair).sum(axis=2) / length
    lines = towards_hair > np.maximum(6, 0.12 * length)
    # Lines that are as common far away from the hair are the pattern of the clothes
    clothes = cloth & (view.chances[..., CLOTHES] > 0.5) & ~grow(hair, 0.15 * u)
    share = lambda part: lines[part].mean() if part.sum() > 100 else 0.0
    if share(clothes & near) < 2 * share(clothes & ~grow(hair, 0.80 * u)):
        lines &= view.chances[..., CLOTHES] < 0.5
    if view.has_beard:                                              # its own edge would be smeared over the neck
        lines &= (view.chances[..., CLOTHES] > 0.5) | ~grow(view.chances[..., FACE] > 0.5, 0.30 * u)
    return near & lines


def rough_picture(view: View, unknown: np.ndarray) -> np.ndarray:
    """What is probably behind the hair: wall, and below the line of the shoulders the clothes, as soft colours."""
    u, x, y = view.unit, view.x, view.y
    photo, known = view.photo.astype(np.float32), ~unknown
    body = view.chances[..., CLOTHES] + view.chances[..., BODY] > 0.5
    shoulders = 1.95 + 0.30 * np.maximum(0, np.abs(x) - 0.5)
    # Where a shoulder can be seen against the wall, it says how high the shoulders are in this photo
    edge = body & known & np.roll((view.chances[..., BACKGROUND] > 0.5) & known, 2, axis=0) & (np.abs(x) > 0.7) & (np.abs(x) < 2.0) & (y > 1.2)
    if edge.sum() > 0.25 * u:
        shoulders = shoulders + np.clip(np.median((y - shoulders)[edge]), -0.6, 0.8)
    wall_known = known & ~body & ~view.oval & (view.chances[..., HAIR] < 0.2)
    cloth_known = known & (view.chances[..., CLOTHES] > 0.5)
    if cloth_known.sum() < 100:
        cloth_known = known & body
    guess = spread(photo, wall_known, 0.35 * u) if wall_known.sum() > 100 else cv2.inpaint(view.photo, unknown.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
    if cloth_known.sum() > 100:
        torso = soften((y > shoulders) & (np.abs(x) < 2.3), 0.06 * u)[..., None]
        guess += (spread(photo, cloth_known, 0.35 * u) - guess) * torso
    return guess


def box_around(head: LandmarkResult, shape, left: float, top: float, right: float, bottom: float) -> Box:
    """A box in head units, cut off at the edges of the photo."""
    (ex, ey), u = head.eyes, head.unit
    return (max(0, int(ex + left * u)), max(0, int(ey + top * u)),
            min(shape[1], int(ex + right * u)), min(shape[0], int(ey + bottom * u)))


def fade_at_sides(view: View, shape, width: float) -> np.ndarray:
    """1 inside the box, down to 0 at the sides that cut through the photo, so the box never shows."""
    h, w = view.photo.shape[:2]
    left, top, right, bottom = view.box
    rows, cols = np.ones(h), np.ones(w)
    if top > 0: rows = np.minimum(rows, np.arange(h) / width)
    if bottom < shape[0]: rows = np.minimum(rows, np.arange(h)[::-1] / width)
    if left > 0: cols = np.minimum(cols, np.arange(w) / width)
    if right < shape[1]: cols = np.minimum(cols, np.arange(w)[::-1] / width)
    return np.minimum(rows[:, None], cols[None]).astype(np.float32)


def even_out(painted: np.ndarray, photo: np.ndarray, known: np.ndarray, sigma: float, before: np.ndarray, now: np.ndarray) -> np.ndarray:
    """
    The image model shifts colours a little. Measure that where the photo is known, and undo it nearby: on skin with what
    was measured on skin, on the wall with the wall, and on clothes with clothes. Hair gets its colour in another way.

    before, now : what the hair finder sees in the photo and in the painting
    """
    difference = photo.astype(np.float32) - painted
    known = known & (np.abs(difference).max(axis=2) < 60)           # elsewhere the painting shows something else
    corrected = painted.astype(np.float32)
    for kinds in ([BACKGROUND], [BODY, FACE], [CLOTHES]):
        where = known & (before[..., kinds].sum(axis=2) > 0.5)
        if not where.any():
            continue
        if FACE in kinds:               # the eye notices the smallest step in a face, so the skin at the border counts
            shift = from_the_border(difference, where, sigma / 4)
        else:
            weight = cv2.GaussianBlur(where.astype(np.float32), (0, 0), sigma)[..., None]
            shift = cv2.GaussianBlur(difference * where[..., None], (0, 0), sigma) / np.maximum(weight, 0.02) * np.clip(3 * weight, 0, 1)
        corrected += shift * now[..., kinds].sum(axis=2)[..., None]
    return np.clip(corrected, 0, 255)


def not_skin_coloured(picture: np.ndarray, tone: np.ndarray) -> np.ndarray:
    """
    Where a picture of skin has a colour that this person's skin never has, such as red paint. In the shade or with a shine
    on it, skin has less colour. More colour than usual, or another one, is wrong.

    tone : the a and b of this person's skin in CIE Lab
    """
    colour = to_lab(picture)[..., 1:]
    share = np.clip(colour @ tone / max(tone @ tone, 1.0), 0, 1.2)[..., None]
    return np.linalg.norm(colour - share * tone, axis=2) > 20


def calm_skin(painted: np.ndarray, photo: np.ndarray, skin: np.ndarray, now: np.ndarray, u: float) -> np.ndarray:
    """
    Painted skin gets no more colour than this person's own skin nearby. The image model likes an orange glow where skin
    meets hair. A shadow may be there, with as much colour as this person's skin has when it is that dark.

    skin : where the person's own skin can be seen in the photo
    now  : 0 to 1, how much of every pixel in the painting is skin
    """
    if skin.sum() < 60:
        return painted
    lab, seen = to_lab(painted), to_lab(photo)
    own = from_the_border(seen, skin, 0.20 * u)
    levels = by_lightness(seen[skin], (5, 25, 50, 75, 95))
    colourful = lambda light: np.interp(light, levels[:, 0] + np.arange(5) * 1e-3, np.hypot(levels[:, 1], levels[:, 2])) + 1.0
    usual, darker = own[..., 1:], np.clip((lab[..., 0] + 16) / (levels[0, 0] + 16), 0, 1)       # than any skin that can be seen
    most = 1.05 * darker * np.maximum(1, colourful(lab[..., 0]) / colourful(own[..., 0]))      # never paler than the skin beside it
    share = (lab[..., 1:] * usual).sum(axis=2) / np.maximum((usual ** 2).sum(axis=2), 1.0)
    other = lab[..., 1:] - share[..., None] * usual                 # another colour than that of the skin
    other *= np.minimum(1, 3 / np.maximum(np.linalg.norm(other, axis=2), 1e-3))[..., None]
    lab[..., 1:] += (np.minimum(share, most)[..., None] * usual + other - lab[..., 1:]) * np.clip(now, 0, 1)[..., None]
    return np.where((now > 0)[..., None], to_rgb(lab), painted)     # everything else stays exactly as it is


def plain_wall(photo: np.ndarray, wall: np.ndarray, u: float) -> Optional[np.ndarray]:
    """
    What a plain wall looks like behind the hair too: a soft change of light, fitted to the part that can be seen, and next to
    that part also what it is off by, such as a shadow. Nothing if there are things on the wall.
    """
    rows, cols = (v[::max(1, len(v) // 4000)] for v in np.nonzero(wall))
    if len(rows) < 500:
        return None
    h, w = wall.shape
    bends = lambda r, c: np.stack([np.ones_like(r), r, c, r * r, r * c, c * c], axis=-1)
    seen, terms = photo[rows, cols].astype(float), bends(2 * rows / h - 1, 2 * cols / w - 1)
    fits = np.ones(len(rows), bool)
    for _ in range(6):                                              # a shoulder may be among it, so what does not fit is left out
        some = terms[fits]
        fitted = np.linalg.solve(some.T @ some + np.diag([0, 1, 1, 9, 9, 9]) * len(some) * 1e-4, some.T @ seen[fits])
        error = np.abs(terms @ fitted - seen).max(axis=1)
        fits = error < max(8, 2.5 * np.median(error))
    if fits.mean() < 0.7 or np.sqrt((error[fits] ** 2).mean()) > 5:
        return None
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    low, high = np.percentile(seen[fits], (1, 99), axis=0)
    light = np.clip(bends(y, x) @ fitted, low - 6, high + 6).astype(np.float32)
    off = photo.astype(np.float32) - light
    return light + spread(off, wall & (np.abs(off).max(axis=2) < 40), 0.20 * u)


def largest(mask: np.ndarray) -> np.ndarray:
    count, parts, sizes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return parts == 1 + sizes[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else mask


def soft_colours(picture: np.ndarray, wall: np.ndarray, size: float) -> np.ndarray:
    """A wall without details smaller than this. Only wall is mixed, or the colour of the skin beside it would leak in."""
    wall = wall.astype(np.float32)[..., None]
    return cv2.GaussianBlur(picture * wall, (0, 0), size) / (cv2.GaussianBlur(wall, (0, 0), size) + 1e-3)[..., None]


def colour_wall(done: np.ndarray, photo: np.ndarray, painted: np.ndarray, wall_before: np.ndarray, wall_now: np.ndarray, u: float) -> np.ndarray:
    """
    A plain wall gets its own colour back where it was painted, or the outline of the hair would stay visible as a glow.
    A shadow on it stays, and so does fine detail such as single hairs.

    painted     : where the image model has painted
    wall_before : the wall that can be seen in the photo, also where it was painted over
    wall_now    : the wall in the finished picture
    """
    plain = plain_wall(photo, wall_before & ~grow(~wall_before, 0.10 * u), u)
    if plain is None:
        return done
    wall_now = ~largest(~wall_now)                                  # in front of a plain wall there is only the person
    # A glow beside the hair is narrow, but wider than single hairs. In a median they do not count, or the wall between them would change.
    only_wall = np.where(wall_now[..., None], done, plain).clip(0, 255).astype(np.uint8)
    broad = cv2.medianBlur(only_wall, 2 * max(2, int(0.06 * u)) + 1).astype(np.float32)
    shift = to_lab(plain.clip(0, 255)) - to_lab(broad)
    everywhere = np.median(shift[wall_now & painted][:, 0]) if (wall_now & painted).any() else 0
    # What is much darker than the rest is a shadow, and stays. Further away from the person there are no shadows.
    away = cv2.distanceTransform(wall_now.astype(np.uint8), cv2.DIST_L2, 5) / u
    shift[..., 0] = everywhere + np.minimum(shift[..., 0] - everywhere, 8 + 40 * np.clip(away - 0.7, 0, 1))
    up_to_the_head = np.minimum(away_from(~painted, 0.04 * u), away_from(~wall_now, 0.03 * u))[..., None]
    return np.clip(done + (to_rgb(to_lab(broad) + shift) - broad) * up_to_the_head, 0, 255)


def calm_wall(done: np.ndarray, photo: np.ndarray, painted: np.ndarray, wall_before: np.ndarray, wall_now: np.ndarray, u: float) -> np.ndarray:
    """A painted wall may not show finer detail than the real wall around it, so no faint lines appear on a plain one. See colour_wall."""
    untouched = wall_before & ~painted
    known = untouched & ~grow(~untouched, 0.15 * u)
    if known.sum() < 100:
        return done
    if plain_wall(photo, wall_before & ~grow(~wall_before, 0.10 * u), u) is not None:
        wall_now = ~largest(~wall_now)
    detail = done - soft_colours(done, wall_now, 0.10 * u)
    limit = 1 + 3 * spread(np.abs(photo - soft_colours(photo, untouched, 0.10 * u)), known, 0.50 * u)
    where = away_from(~(wall_now & painted), 0.10 * u)[..., None]
    calmed = np.clip(done + (np.clip(detail, -limit, limit) - detail) * where, 0, 255)
    return colour_wall(calmed, photo, painted, wall_before, wall_now, u).astype(np.uint8)


# ---------------------------------------------------------------------------
# The two steps
# ---------------------------------------------------------------------------

class PhotoHair:
    """
    Changes the hair in photos.

    finder : HairFinder, or anything that gives the same chances
    paint  : ImageModel, or anything that repaints the masked part of a picture
    """

    def __init__(self, finder: Callable[[np.ndarray], np.ndarray], paint: Paint):
        self.finder, self.paint = finder, paint
        self._bare = None           # the last photo without its hair, so trying another colour is quicker

    def change(self, photo: np.ndarray, head: LandmarkResult, style: str,
               look: Optional[HairLook] = None, seed: int = 1) -> Tuple[np.ndarray, Dict]:
        """
        The photo with a new hairstyle, and a report of what was done.

        photo : (H, W, 3) RGB uint8
        style : a name from the style catalogue
        look  : a colour from hair_look.COLOURS, or nothing for the person's own hair colour
        """
        u = head.unit
        box = box_around(head, photo.shape, -4, -3.4, 4, 8)
        around = look_at(photo, head, self.finder, box)
        dyed = dyed_hair(photo, head, around, self.finder)
        if dyed is not None:
            around = look_at(photo, head, self.finder, box, dyed)
        if around.head_is_covered():
            return photo, {"head_covered": True, "paintings": 0}
        old = around.hair(0.35)
        sure = left_after_cutting(around, old & (around.chances[..., HAIR] > 0.8), style)
        look = look or read_look(around.photo, shrink(sure, 0.03 * u)) or DEFAULT_LOOK

        # Does the old hair stick out of the new style?
        drawing = CATALOG[style].generate_overlay(640, 832, color=look.rgb)
        left, top, right, bottom = around.box
        under_new = place_hair(drawing, head, photo.shape[1::-1])[top:bottom, left:right, 3] > 40
        sticks_out = (old & ~grow(under_new, 0.12 * u)).sum() / u ** 2 > 0.22

        report = {"head_covered": False, "hair_colour": look.words, "took_off_old_hair": bool(sticks_out), "paintings": 0}
        base = photo
        if sticks_out:
            same = self._bare and self._bare[0] == seed and np.array_equal(self._bare[1], photo)
            if not same:
                self._bare = (seed, photo.copy(), self._take_off(photo, head, around, seed, report))
            base = self._bare[2]
        return self._put_on(base, photo, head, around, style, drawing, look, seed, report), report

    # ---- Step 1 ----

    def _take_off(self, photo, head, around: View, seed: int, report: Dict) -> np.ndarray:
        """The same photo without hair on the head."""
        u = head.unit
        rows, cols = np.nonzero(around.hair(0.35))
        (left, top, _, _), pad, (ex, ey) = around.box, int(u), head.eyes
        box = (max(0, min(left + cols.min() - pad, int(ex - 1.8 * u))), max(0, min(top + rows.min() - pad, int(ey - 2.4 * u))),
               min(photo.shape[1], max(left + cols.max() + pad, int(ex + 1.8 * u))),
               min(photo.shape[0], max(top + rows.max() + pad, int(ey + 2.4 * u))))
        view = look_at(photo, head, self.finder, box, around.dyed).same_beard_as(around)
        look_closer(view, self.finder)
        x, y = view.x, view.y
        hair, on_face = view.hair(0.15), view.hair_on_face()
        hair |= loose_ends(view, hair)

        # Single hairs on clothes or on the neck are filled in from both sides, so the image model has nothing to invent there
        single_hairs = grow(hair_on_clothes(view, hair), 0.04 * u) & ~grow(hair, CLOTHES_STRIP * u)
        view.photo[single_hairs] = cv2.inpaint(view.photo, single_hairs.astype(np.uint8), 3, cv2.INPAINT_TELEA)[single_hairs]

        # The face stays, except for hair lying on it and a strip along the hairline, where skin and hair mix
        mask = grow(hair, 0.30 * u) | grow(on_face, 0.09 * u)
        mask |= fill_notches(mask, 0.50 * u) & (view.chances[..., BACKGROUND] > 0.5)     # the image model would trace a wavy outline
        keep = view.face & ~grow(hair, CHEEK_STRIP * u) & ~grow(on_face, 0.09 * u) & ~(grow(hair, FOREHEAD_STRIP * u) & (y < -0.38))
        if view.fringe_reaches_brows():
            keep &= ~((y < -0.12) & ~view.eyes_nose_mouth)          # forehead and eyebrows were hidden, so they are painted
        keep |= view.eyes_nose_mouth & view.oval

        # Clothes, neck and shoulders that can be seen stay as they are
        seen_clothes, seen_body = view.chances[..., CLOTHES] > 0.5, (view.chances[..., BODY] > 0.5) & ~view.oval
        seen = seen_clothes | seen_body
        if view.has_beard:                                          # it is often wider than the oval of the face
            seen |= (view.chances[..., FACE] > 0.5) & ~view.oval & (y > 0.8)
        seen &= ~grow(hair, CLOTHES_STRIP * u)
        keep |= seen
        mask &= ~keep
        dressed = seen_clothes[y > 1.7].sum() > 6 * seen_body[(y > 1.7) & (np.abs(x) > 0.6)].sum()
        collar = np.percentile(y[seen_clothes & (np.abs(x) < 0.8)], 3) if (seen_clothes & (np.abs(x) < 0.8)).sum() > 50 else 2.0
        must_be_dressed = mask & dressed & (y > collar + 0.1) & (y > 1.6) & ~grow(seen_body, 0.35 * u)

        # Start from skin where the head is, and from wall and clothes everywhere else
        clean = ~grow(hair | on_face, 0.12 * u)
        skin = view.skin & clean & ~view.eyes_nose_mouth & ((y < -0.30) | (np.abs(x) > 0.40)) & (y < 0.55)
        start = rough_picture(view, mask | view.oval)
        if skin.sum() > 60:
            skull = (np.hypot(x / 0.98, (y + 0.20) / 1.34) < 1) & (y < 0)
            smooth = spread(view.photo.astype(np.float32), skin, 0.30 * u) * (1 - 0.18 * np.clip(np.abs(x) - 0.55, 0, 0.45) / 0.45)[..., None]
            start += (smooth - start) * soften(skull | view.oval, 0.05 * u)[..., None]
        start = np.where(mask[..., None], start, view.photo).clip(0, 255).astype(np.uint8)

        behind = mask & (y < 1.2) & ~(np.hypot(x / 1.15, (y - 0.1) / 1.75) < 1)      # what was behind the hair, next to the head
        expected = cv2.GaussianBlur(cv2.inpaint(view.photo, mask.astype(np.uint8), 5, cv2.INPAINT_TELEA), (0, 0), 0.30 * u).astype(np.float32)
        forehead = view.oval & (y < -0.45)
        scalp = (np.hypot(x / 1.35, (y + 0.2) / 1.70) < 1) & (y < 0.2) & ~forehead      # stubble here ends up under the new hair
        near_hair = soften(grow(hair | on_face, 0.17 * u), 0.05 * u)                     # further away, the photo itself is used
        above_ears = mask & (np.hypot(x / 1.5, (y + 0.2) / 1.9) < 1) & (y < -0.4)         # ears are redder than the rest
        tone = np.median(to_lab(view.photo)[skin][:, 1:], axis=0) if skin.sum() > 60 else None
        best, so_far, area, begin = None, view.photo, mask, start
        for attempt in range(TRIES):
            painted = self.paint(begin, area, NO_HAIR, NOT_WITHOUT_HAIR, 0.95, 7.5, seed + 50 * attempt)
            painted = even_out(painted, so_far, shrink(~area, 0.04 * u), 0.30 * u, self.finder(so_far), self.finder(painted))
            blend = np.clip(soften(shrink(area, 0.03 * u), 0.05 * u) - soften(shrink(keep, 0.03 * u), 0.04 * u), 0, 1)
            blend = np.minimum(blend, near_hair) * fade_at_sides(view, photo.shape, 0.12 * u)
            blend = (blend * away_from(view.eyes_nose_mouth | seen, 0.06 * u))[..., None]
            done = np.clip(painted * blend + so_far * (1 - blend), 0, 255).astype(np.uint8)
            report["paintings"] += 1

            # Is hair left, is any on the forehead, is something new behind the person, are the clothes still there,
            # and does the head have the colour of this person's skin?
            now = self.finder(done)
            hair_now = (now[..., HAIR] > 0.4) & mask & ~view.beard
            if view.dyed is not None:
                hair_now |= (now[..., OTHER] > 0.5) & mask & view.dyed[box[1]:box[3], box[0]:box[2]]
            left_over = float((hair_now & ~scalp).sum() / max(1, hair.sum()))
            on_forehead = float(hair_now[forehead].mean()) if forehead.any() else 0.0
            strange = np.abs(cv2.GaussianBlur(done, (0, 0), 0.30 * u).astype(np.float32) - expected).mean(axis=2)
            strange = float(strange[behind].mean() / 100) if behind.sum() > 50 else 0.0
            bare_skin = float(((now[..., BODY] > 0.5) & must_be_dressed).sum() / u ** 2)
            head_now = above_ears & (now[..., BACKGROUND] < 0.3) & (now[..., HAIR] < 0.3)
            wrong_colour = float((not_skin_coloured(done, tone) & head_now).sum() / u ** 2) if tone is not None else 0.0
            score = left_over + 2 * on_forehead + 0.5 * strange + 2 * bare_skin + 2 * wrong_colour
            if best is None or score < best[0]:
                best = (score, done, head_now, {"old_hair_left": round(left_over, 3), "strange": round(strange, 3), "bare_skin": round(bare_skin, 2),
                                                "wrong_colour": round(wrong_colour, 3)})
            fits = strange < 0.45 and bare_skin < 0.10 and wrong_colour < 0.02
            if fits and left_over < 0.05 and on_forehead < 0.03:
                break
            if fits:                                                # go over the hair that is left
                so_far, area = done, grow(hair_now & ~scalp, 0.25 * u) & ~keep
                begin = cv2.inpaint(done, area.astype(np.uint8), 5, cv2.INPAINT_TELEA)
            else:                                                   # start again
                so_far, area, begin = view.photo, mask, start
        _, done, head_now, found = best
        report.update(found)
        if found["wrong_colour"] >= 0.02:                           # in every attempt, so at least the colour is put right
            where = soften(grow(head_now, 0.05 * u), 0.02 * u) * away_from(~mask, 0.03 * u)
            done = calm_skin(done, view.photo, skin, where, u).clip(0, 255).astype(np.uint8)
        wall = lambda chances: chances[..., BACKGROUND] > 0.5
        bare = calm_wall(done, view.photo, mask, wall(view.chances) & ~grow(hair, 0.05 * u), wall(self.finder(done)), u)
        out = photo.copy()
        left, top, right, bottom = box
        out[top:bottom, left:right] = bare
        return out

    # ---- Step 2 ----

    def _put_on(self, base, photo, head, around: View, style: str, drawing, look: HairLook, seed: int, report: Dict,
                box: Optional[Box] = None, looks: int = 1) -> np.ndarray:
        """The new style, painted onto a head that has no more hair than fits under it."""
        u, short = head.unit, style in SHORT
        lowest = np.nonzero(drawing[..., 3].max(axis=1) > 40)[0].max() / len(drawing) * HEIGHT + TOP
        box = box or box_around(head, photo.shape, *((-2.1, -2.6, 2.1, 1.7) if lowest < 1.2 else (-2.7, -2.7, 2.7, 3.8)))
        view = look_at(base, head, self.finder, box, None if report["took_off_old_hair"] else around.dyed).same_beard_as(around)
        x, y, left = view.x, view.y, view.hair(0.35)

        # The drawing, narrowed and flattened to this person's head
        no_hair = report["took_off_old_hair"] or not left.any()
        before = look_at(photo, head, self.finder, box, around.dyed).same_beard_as(around)
        scalp = view.bald_head(before.hair(0.35)) if no_hair else np.zeros_like(left)
        size = _head_size(view, scalp | (view.chances[..., HAIR] + view.chances[..., FACE] > 0.5))
        placed = place_hair(_fit(drawing, *size), head, photo.shape[1::-1])
        more = _room_for(placed[..., 3] > 40, box, u)
        if more != box and looks < 3:
            return self._put_on(base, photo, head, around, style, drawing, look, seed, report, more, looks + 1)
        drawn = placed[box[1]:box[3], box[0]:box[2]]
        new = drawn[..., 3] > 40

        # Hair starts at the hairline and may cover the sides of the face, or the forehead when it has a fringe
        shift, width, _ = size
        may_cover = new & ((np.abs(x - shift) > (0.80 if short else 0.70) * width) | (style in COVERS_FOREHEAD))
        face = view.face
        bare = np.zeros_like(new)
        if no_hair:
            above = y < _hairline(before) + 0.25 * x ** 2
            face &= ~above
            bare = above & scalp & ~new                             # no scalp may show above the hairline
        keep = (shrink(face, 0.07 * u) & ~grow(may_cover, 0.03 * u)) | (view.eyes_nose_mouth & view.oval)
        mask = (grow(left, 0.14 * u) | grow(new | bare, (0.09 if short else 0.16) * u)) & ~keep

        # Start from the photo without its old hair, with the drawing on top
        start = view.photo
        was_hair = grow(left, 0.08 * u)
        gone = was_hair & ~new
        if gone.any():
            beside = gone & (np.hypot(x / 1.10, (y + 0.10) / 1.65) > 1)       # on the wall, the old hair next to it would be smeared in
            start = cv2.inpaint(start, gone.astype(np.uint8), 5, cv2.INPAINT_TELEA)
            start = np.where(beside[..., None], rough_picture(view, was_hair), start)
        thin_hair = 0.75 * soften(bare, 0.03 * u)[..., None]
        start = np.array(look.rgb) * thin_hair + start * (1 - thin_hair)
        colours = drawn[..., :3].astype(np.float32)
        solid = (drawn[..., 3] / 255.0 * (1 - soften(view.skin & ~may_cover, 0.03 * u))).astype(np.float32)
        if style not in MOSTLY_SHAPE:                               # only light and shade: drawn strands would come out as thick, combed ones
            colours = cv2.GaussianBlur(colours * solid[..., None], (0, 0), 0.08 * u) / (cv2.GaussianBlur(solid, (0, 0), 0.08 * u) + 1e-3)[..., None]
            solid = soften(solid, 0.02 * u)
        start = np.clip(colours * solid[..., None] + start * (1 - solid[..., None]), 0, 255).astype(np.uint8)
        own_hair = _own_hair(before, look, style)

        prompt = f"RAW photo, natural portrait photo of a person with {DESCRIPTIONS[style]}, {look.words} hair, {_LOOK}"
        known = shrink(~mask, 0.04 * u)
        allowed = np.clip(soften(shrink(mask, 0.02 * u), 0.03 * u) - soften(keep, 0.02 * u), 0, 1) * fade_at_sides(view, photo.shape, 0.12 * u)
        allowed = allowed * away_from(view.eyes_nose_mouth, 0.06 * u)
        # Skin to compare the painted skin with: that in the photo, also where it is painted over, and the skin that is beside it now
        sides = ~view.eyes_nose_mouth & ((y < -0.30) | (np.abs(x) > 0.40)) & (y < 0.55)
        in_photo = before.skin & ~grow(before.hair(0.15), 0.05 * u) & sides
        with_skin, own_skin = np.where(in_photo[..., None], before.photo, view.photo), in_photo | (view.skin & known & sides)
        upper_face = soften((view.oval & (y < 0.55)) | (y < -0.40), 0.05 * u)       # without the ears, which are redder
        should_be_hair, enough = new & mask & (y < 0.3), ENOUGH.get(style, 0.45)
        best = None
        for attempt in range(TRIES):
            painted = self.paint(start, mask, prompt, AVOID.get(style, "") + NOT_IN_HAIR, 0.92 - 0.07 * attempt, 4.5, seed + 50 * attempt, own_hair)
            now = self.finder(painted)
            painted = even_out(painted, view.photo, known, 0.30 * u, view.chances, now)
            painted = calm_skin(painted, with_skin, own_skin, (now[..., FACE] + now[..., BODY]) * upper_face, u).clip(0, 255).astype(np.uint8)
            report["paintings"] += 1
            done, hair = self._blend(view, painted, allowed, left, new | bare if short else bare, look)
            # Did the style come out, and in the right colour?
            covered = float(hair[should_be_hair].mean()) if should_be_hair.any() else 1.0
            off = distance(painted, hair, look) if hair.sum() > 200 else 100.0
            score = min(covered / enough, 1) - max(0, off - 20) / 60
            if best is None or score > best[0]:
                best = (score, done, {"new_hair_covers": round(covered, 2), "colour_was_off": round(off)})
            if covered > enough and off < 30:
                break
        report.update(best[2])
        wall = lambda chances: chances[..., BACKGROUND] > 0.5
        done = colour_wall(best[1], view.photo, mask, wall(view.chances) & ~grow(left, 0.05 * u), wall(self.finder(best[1])), u)
        out = base.copy()
        out[box[1]:box[3], box[0]:box[2]] = done.astype(np.uint8)
        return out

    def _blend(self, view: View, painted, allowed, old, cover, look: HairLook) -> Tuple[np.ndarray, np.ndarray]:
        """Colour the painted hair, then take only the hair, and the places that must be covered, into the photo."""
        u, a = view.unit, allowed[..., None]
        together = (painted * a + view.photo * (1 - a)).astype(np.uint8)
        chance = self.finder(together)[..., HAIR].astype(np.float32) * ~view.beard
        matte = follow_edges(chance, together, max(2, int(0.06 * u)))
        hair = (matte > 0.6) & (chance > 0.5)
        coloured = give_look(painted, hair, matte, look, 0.07 * u) if hair.sum() > 200 else painted.astype(np.float32)
        # The join lies outside the hair, so its outline stays crisp
        area = np.maximum(soften(grow(hair, 0.15 * u), 0.05 * u), soften(grow(old | cover, 0.08 * u), 0.03 * u))
        a = np.minimum(area, allowed)[..., None]
        return np.clip(coloured * a + view.photo * (1 - a), 0, 255).astype(np.uint8), hair


def _own_hair(view: View, look: HairLook, style: str) -> Optional[OwnHair]:
    """The person's own hair in the wanted colour, for the image model to look at. Nothing for someone who is bald."""
    hair = view.hair(0.35)
    sure = shrink(left_after_cutting(view, hair & (view.chances[..., HAIR] > 0.7), style), 2)
    if sure.sum() < 0.10 * view.unit ** 2:
        return None
    photo = view.photo
    if not look.is_own:
        coloured = give_look(photo, sure, soften(hair, 2), replace(look, is_own=True), 0.07 * view.unit)
        photo = np.where(grow(hair, 7)[..., None], coloured, photo).clip(0, 255).astype(np.uint8)
    return OwnHair(photo, sure, closely=style not in MOSTLY_SHAPE, from_the_start=style not in OWN_PATTERN)


def _hairline(view: View) -> float:
    """How high the forehead goes in the middle, for someone whose old hair is taken off."""
    middle = view.y[view.skin & (np.abs(view.x) < 0.30)]
    if len(middle) < 50 or view.fringe_reaches_brows():
        return -0.93                                                # it cannot be seen, so the usual height
    return float(np.clip(np.percentile(middle, 1), -1.15, -0.80))


def _head_size(view: View, head: np.ndarray) -> Tuple[float, float, float]:
    """This head next to the one the hairstyles are drawn for: sideways shift, width and height."""
    rows, cols = np.nonzero(head)
    x, y = view.x[rows, cols], view.y[rows, cols]
    top, band = y[np.abs(x) < 0.4], x[(y > -1.0) & (y < -0.45)]
    if len(top) < 50 or len(band) < 50:
        return 0.0, 1.0, 1.0
    left, right = np.percentile(band, (1.5, 98.5))
    return (float(np.clip((left + right) / 2, -0.35, 0.35)), float(np.clip((right - left) / 2 / 1.06, 0.84, 1.12)),
            float(np.clip(-np.percentile(top, 0.5) / 1.62, 0.84, 1.15)))


def _room_for(hair: np.ndarray, box: Box, u: float) -> Box:
    """
    A box with enough room for this hair. Big hair on a big, turned or tilted head can go beyond the usual one, and would end
    there in a straight line.
    """
    rows, cols = np.nonzero(hair)
    left, top, right, bottom = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    near, room, (h, w) = 0.15 * u, 0.30 * u, hair.shape
    return (max(0, int(left - room)) if left < box[0] + near else box[0], max(0, int(top - room)) if top < box[1] + near else box[1],
            min(w, int(right + room)) if right > box[2] - near else box[2], min(h, int(bottom + room)) if bottom > box[3] - near else box[3])


def _fit(drawing: np.ndarray, shift: float, across: float, up: float) -> np.ndarray:
    """Move and narrow a hairstyle drawing, and flatten the part above the eyes."""
    h, w = drawing.shape[:2]
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * WIDTH + LEFT, (np.arange(h) + 0.5) / h * HEIGHT + TOP)
    from_x = (((x - shift) / across - LEFT) / WIDTH * w - 0.5).astype(np.float32)
    from_y = ((np.where(y < 0, y / up, y) - TOP) / HEIGHT * h - 0.5).astype(np.float32)
    flat = drawing.astype(np.float32)
    flat[..., :3] *= flat[..., 3:] / 255
    flat = cv2.remap(flat, from_x, from_y, cv2.INTER_LINEAR, borderValue=0)
    flat[..., :3] /= np.maximum(flat[..., 3:] / 255, 1e-3)
    return np.clip(flat, 0, 255).astype(np.uint8)
