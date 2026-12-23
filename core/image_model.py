"""
image_model.py — Repaint part of a photo with a pretrained image model, on this computer.

The model is Realistic Vision 5.1 (inpainting), a fine-tuned Stable Diffusion 1.5. It needs an NVIDIA
graphics card with about 4 GB of memory. The descriptions it follows are fixed in photo_hair.py: nothing
typed by a user ever reaches it.

While the model paints new hair, it can look at the person's own hair, so that the result does not look like
someone else's. The photo goes through the network next to the picture that is being painted. In the
self-attention layers, where every part of a picture is compared with all its other parts, the painted picture
is then also compared with the hair in the photo. This way it takes over texture, thickness and shine, without
any training ("reference-only" attention).

The first steps of a painting decide its shape and the later ones its fine texture. For a style with a pattern of
its own, such as straight hair or braids, the model therefore starts to look only when the shape is there.
"""

from typing import NamedTuple, Optional

import numpy as np
from PIL import Image

MODEL = "Uminosachi/realisticVisionV51_v51VAE-inpainting"
REVISION = "842b8e36533db07f4f7d421001d423f1788f4a0e"     # this exact version
AREA = 640 * 768                                          # pixels the model works on
STEPS = 20
PHOTO_WORDS = "RAW photo, close-up of natural hair, realistic"
SHAPE_IS_THERE = 650                                      # noise level, from 1000 at the start to 0


class OwnHair(NamedTuple):
    """The hair the image model may look at."""
    photo: np.ndarray           # (H, W, 3) RGB uint8, the same part of the photo as the picture to paint
    where: np.ndarray           # (H, W) bool, true on the hair
    closely: bool = True        # take over its texture closely, or only a little
    from_the_start: bool = True # or only once the shape is there


class _SeesOwnHair:
    """A self-attention layer in which the painted pictures also see the hair in the photo, which comes last in the batch."""

    def __init__(self, usual, model: "ImageModel"):
        self.usual, self.model = usual, model

    def __call__(self, attn, states, encoder_hidden_states=None, *rest, **settings):
        if not self.model._is_looking:
            return self.usual(attn, states, encoder_hidden_states, *rest, **settings)
        cat = self.model._torch.cat
        photo = states[-1:]
        hair = photo[:, self.model._hair_at[states.shape[1]]]
        # The first picture is painted without the description and the second one with it. What only the second
        # one sees counts more, because the model goes further in the direction in which the two differ.
        sees_hair = (not self.model._own_hair.closely, True)
        pictures = [self.usual(attn, picture, cat([picture, hair], dim=1) if sees else None)
                    for picture, sees in zip(states[:-1].split(1), sees_hair)]
        return cat(pictures + [self.usual(attn, photo)])


class ImageModel:
    def __init__(self):
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline
        if not torch.cuda.is_available():
            raise RuntimeError("no NVIDIA graphics card was found")
        self._torch = torch
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float16, use_safetensors=True, local_files_only=True,
            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.enable_tiling()
        self._pipe = pipe.to("cuda")

        self._own_hair, self._is_looking = None, False
        layers = pipe.unet.attn_processors
        pipe.unet.set_attn_processor({name: _SeesOwnHair(usual, self) if name.endswith("attn1.processor") else usual
                                      for name, usual in layers.items()})
        pipe.unet.register_forward_pre_hook(self._add_photo, with_kwargs=True)
        pipe.unet.register_forward_hook(self._drop_photo)

    def __call__(self, picture: np.ndarray, mask: np.ndarray, prompt: str, avoid: str, strength: float,
                 guidance: float, seed: int, own_hair: Optional[OwnHair] = None) -> np.ndarray:
        """
        The picture with the masked part repainted.

        picture  : (H, W, 3) RGB uint8. How far it is followed inside the mask depends on strength.
        mask     : (H, W) bool, true where the model may paint
        strength : 1 ignores what is under the mask, lower values stay closer to it
        guidance : how strictly the description is followed
        own_hair : hair whose texture the new hair should have
        """
        h, w = picture.shape[:2]
        scale = (AREA / (w * h)) ** 0.5
        size = tuple(max(1, round(side * scale / 64)) * 64 for side in (w, h))
        steps = STEPS if strength >= 1 else round(STEPS / strength)
        with self._torch.inference_mode():
            try:
                if own_hair is not None:
                    self._look_at(own_hair, size, seed)
                result = self._pipe(
                    prompt=prompt, negative_prompt=avoid,
                    image=Image.fromarray(picture).resize(size, Image.LANCZOS),
                    mask_image=Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BILINEAR),
                    width=size[0], height=size[1], strength=strength, guidance_scale=guidance,
                    num_inference_steps=steps, generator=self._torch.Generator("cuda").manual_seed(seed)).images[0]
            finally:
                self._own_hair, self._is_looking = None, False
        return np.array(result.resize((w, h), Image.LANCZOS))

    # ---- Looking at the person's own hair ----

    def _look_at(self, own_hair: OwnHair, size, seed: int) -> None:
        """Prepare the photo for the network, and work out which parts of it are hair."""
        torch, pipe, (width, height) = self._torch, self._pipe, size
        pixels = pipe.image_processor.preprocess(Image.fromarray(own_hair.photo).resize(size, Image.LANCZOS))
        self._photo = pipe.vae.encode(pixels.to("cuda", torch.float16)).latent_dist.mode() * pipe.vae.config.scaling_factor
        self._noise = torch.randn(self._photo.shape, generator=torch.Generator("cuda").manual_seed(seed + 9),
                                  device="cuda", dtype=torch.float16)
        self._photo_words = pipe.encode_prompt(PHOTO_WORDS, "cuda", 1, False)[0]
        where = torch.from_numpy(own_hair.where.astype(np.float32))[None, None]
        hair_at = {}
        for step in (8, 16, 32, 64):                    # the network looks at a picture in four sizes
            rows, cols = height // step, width // step
            share = torch.nn.functional.interpolate(where, (rows, cols), mode="area").flatten()
            hair = torch.nonzero(share > 0.6).flatten()
            hair_at[rows * cols] = (hair if len(hair) > 3 else share.topk(4).indices).cuda()
        self._own_hair, self._hair_at = own_hair, hair_at

    def _add_photo(self, unet, inputs, settings):
        """Before each step: put the photo, with as much noise as the painted pictures have, last in the batch."""
        cat, (pictures, step) = self._torch.cat, inputs
        self._is_looking = self._own_hair is not None and (self._own_hair.from_the_start or float(step) < SHAPE_IS_THERE)
        if not self._is_looking:
            return None
        noisy = self._pipe.scheduler.add_noise(self._photo, self._noise, step.reshape(1))
        nothing_hidden = self._torch.zeros_like(noisy[:, :1])
        photo = cat([noisy, nothing_hidden, self._photo], dim=1).to(pictures.dtype)
        words = cat([settings["encoder_hidden_states"], self._photo_words])
        return (cat([pictures, photo]), step), {**settings, "encoder_hidden_states": words}

    def _drop_photo(self, unet, inputs, output):
        """After each step: only the painted pictures go on."""
        return (output[0][:-1],) if self._is_looking else None
