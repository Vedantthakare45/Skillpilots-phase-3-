"""Create a small synthetic image dataset for a quick smoke test of the project.

Draws coloured circles, squares and triangles on random backgrounds, one folder
per class. Replace it with your own images for real use.

Usage:
    python make_sample_dataset.py                 # -> sample_data/ (3 classes x 60 images)
    python make_sample_dataset.py --per-class 100 --size 128
"""

import argparse
import os
import random

from PIL import Image, ImageDraw


def draw_shape(shape: str, size: int, rng: random.Random) -> Image.Image:
    """One image: a random-coloured shape of the given kind on a random background."""
    img = Image.new("RGB", (size, size), tuple(rng.randint(150, 255) for _ in range(3)))
    d = ImageDraw.Draw(img)
    color = tuple(rng.randint(0, 120) for _ in range(3))
    r = rng.randint(size // 5, size // 3)
    cx, cy = rng.randint(r, size - r), rng.randint(r, size - r)
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    else:  # triangle
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description="Create a synthetic shapes dataset.")
    p.add_argument("--output", default="sample_data")
    p.add_argument("--per-class", type=int, default=60)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    for shape in ("circle", "square", "triangle"):
        folder = os.path.join(args.output, shape)
        os.makedirs(folder, exist_ok=True)
        for i in range(args.per_class):
            draw_shape(shape, args.size, rng).save(os.path.join(folder, f"{shape}_{i:03d}.png"))
    print(f"Created {3 * args.per_class} images in {args.output}/")
    print(f"Try: python train.py --data-dir {args.output} --img-size {args.size} --head-epochs 5")


if __name__ == "__main__":
    main()
