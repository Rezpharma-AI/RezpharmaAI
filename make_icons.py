from PIL import Image, ImageDraw, ImageFont
import os

SIZE = 512
BG_DARK = (11, 31, 58)       # #0B1F3A — matches body background
BG_LIGHT = (16, 26, 46)      # #101a2e — matches card-dark
TEAL = (45, 212, 191)         # #2DD4BF
SKY = (56, 189, 248)          # #38BDF8

def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))

def make_icon(size):
    img = Image.new("RGB", (size, size), BG_DARK)
    px = img.load()
    # Vertical gradient from BG_DARK to BG_LIGHT (subtle, matches site palette)
    for y in range(size):
        t = y / size
        color = lerp(BG_DARK, BG_LIGHT, t)
        for x in range(size):
            px[x, y] = color

    draw = ImageDraw.Draw(img)

    # Rounded outer ring (thin teal accent)
    margin = int(size * 0.07)
    ring_w = max(2, int(size * 0.012))
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=int(size * 0.22),
        outline=TEAL,
        width=ring_w,
    )

    # Draw "R" — try to use a real bold font, fall back to PIL default
    letter = "R"
    font = None
    for path in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
    ):
        if os.path.exists(path):
            font = ImageFont.truetype(path, int(size * 0.62))
            break
    if font is None:
        font = ImageFont.load_default()

    # Measure & center
    bbox = draw.textbbox((0, 0), letter, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1] - int(size * 0.02)

    # Soft shadow (offset copy, dark)
    draw.text((x + int(size * 0.015), y + int(size * 0.015)), letter, font=font, fill=(0, 0, 0))

    # Gradient-looking fill: draw the letter, then tint the vertical midline
    draw.text((x, y), letter, font=font, fill=TEAL)
    # Overlay a sky-blue gradient strip in the lower half of the letter for depth
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for i in range(int(size * 0.5)):
        yy = y + h - i
        if 0 <= yy < size:
            t = i / max(1, int(size * 0.5))
            odraw.line([(x, yy), (x + w, yy)], fill=(SKY[0], SKY[1], SKY[2], int(120 * t)))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    return img

# Write both sizes
icon512 = make_icon(512)
icon512.save("icon-512.png", "PNG", optimize=True)
icon512.resize((192, 192), Image.LANCZOS).save("icon-192.png", "PNG", optimize=True)

# Also generate a small favicon.ico (16, 32, 48 multi-size)
icon512.resize((48, 48), Image.LANCZOS).save(
    "favicon.ico", "ICO",
    sizes=[(16, 16), (32, 32), (48, 48)]
)

print("Wrote icon-512.png, icon-192.png, favicon.ico")
print("Files:", [f for f in os.listdir(".") if f.endswith((".png", ".ico"))])