import numpy as np
from PIL import Image

IMG_SIZE = 224


def load_square(source):
    "Read an image, scale high bit-depth files to 8 bit, pad to a square and resize."
    img = Image.open(source)
    if img.mode.startswith(("I", "F")):
        a = np.asarray(img, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        img = Image.fromarray(a.astype(np.uint8))
    img = img.convert("RGB")
    side = max(img.size)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def to_input(img):
    "PIL image -> float32 array of shape (1, 3, H, W) in [0, 1]."
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
