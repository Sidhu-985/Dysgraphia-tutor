"""Draws the app icon (the same pen-stroke mark as lib/widgets/brand.dart,
LogoMarkPainter) and writes the Android and web icon files.
Original artwork; needs Pillow. Run from source/tablet_app:  python tool/make_icons.py
"""
from PIL import Image, ImageDraw

NAVY, TEAL, ROYAL, WHITE = (20, 36, 58), (33, 169, 154), (65, 105, 225), (255, 255, 255)


def cubic(p0, p1, p2, p3, n=200):
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        yield tuple(u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d for a, b, c, d in zip(p0, p1, p2, p3))


def mark(size, pad=0.0, round_tile=True):
    """pad: fraction of empty margin (maskable icons keep the mark in the safe zone)."""
    k = 4
    S = size * k
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if round_tile:
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.28), fill=NAVY)
    else:
        d.rectangle([0, 0, S, S], fill=NAVY)
    s = S * (1 - 2 * pad)
    o = S * pad
    P = lambda x, y: (o + s * x, o + s * y)
    dot = lambda c, r, col: d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col)
    d.line([P(0.18, 0.70), P(0.82, 0.70)], fill=(255, 255, 255, 46), width=max(1, int(s * 0.035)))
    r = s * 0.085 / 2
    for seg in ((P(0.22, 0.70), P(0.48, 0.70), P(0.66, 0.22), P(0.48, 0.26)),
                (P(0.48, 0.26), P(0.32, 0.30), P(0.46, 0.70), P(0.78, 0.70))):
        for pt in cubic(*seg):
            dot(pt, r, TEAL)
    dot(P(0.22, 0.70), s * 0.065, WHITE)
    dot(P(0.78, 0.70), s * 0.045, ROYAL)
    return im.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    for name, px in (("mdpi", 48), ("hdpi", 72), ("xhdpi", 96), ("xxhdpi", 144), ("xxxhdpi", 192)):
        mark(px).save(f"android/app/src/main/res/mipmap-{name}/ic_launcher.png")
    mark(192).save("web/icons/Icon-192.png")
    mark(512).save("web/icons/Icon-512.png")
    mark(192, pad=0.14, round_tile=False).save("web/icons/Icon-maskable-192.png")
    mark(512, pad=0.14, round_tile=False).save("web/icons/Icon-maskable-512.png")
    mark(32).save("web/favicon.png")
    print("icons written")
