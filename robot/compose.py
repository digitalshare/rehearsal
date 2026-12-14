"""Paste a character (flat-background reference image) into a scene plate as a FastPAN2 starting frame.

    ../.venv/bin/python compose.py assets/KESAR_model_reference.jpg chartest/shop_plate.jpg seed/kesar_shop.jpg --height 430 --x 640 --feet 655
"""
import argparse
from PIL import Image, ImageDraw, ImageFilter


def cutout(path, thresh=28):
    src = Image.open(path).convert("RGB")
    w, h = src.size
    m, key = src.copy(), (255, 0, 255)
    # flood-fill the flat background from the borders so interior greys survive
    for xy in [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3), (w // 2, 2), (2, h // 2), (w - 3, h // 2)]:
        if m.getpixel(xy) != key:
            ImageDraw.floodfill(m, xy, key, thresh=thresh)
    alpha = Image.eval(Image.frombytes("L", (w, h), bytes(0 if p == key else 255 for p in m.getdata())), lambda v: v)
    alpha = alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    src.putalpha(alpha)
    return src.crop(alpha.getbbox())


def compose(char, plate, out, height=430, x=640, feet=655, thresh=28):
    cut = cutout(char, thresh)
    cut = cut.resize((int(cut.width * height / cut.height), height), Image.LANCZOS)
    bg = Image.open(plate).convert("RGBA").resize((1248, 704))
    left = x - cut.width // 2
    sh = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([left - 10, feet - 16, left + cut.width + 10, feet + 12], fill=(0, 0, 0, 95))
    bg = Image.alpha_composite(bg, sh.filter(ImageFilter.GaussianBlur(9)))
    bg.alpha_composite(cut, (left, feet - height))
    bg.convert("RGB").save(out, quality=93)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("char"); p.add_argument("plate"); p.add_argument("out")
    p.add_argument("--height", type=int, default=430); p.add_argument("--x", type=int, default=640)
    p.add_argument("--feet", type=int, default=655); p.add_argument("--thresh", type=int, default=28)
    a = p.parse_args()
    compose(a.char, a.plate, a.out, a.height, a.x, a.feet, a.thresh)
