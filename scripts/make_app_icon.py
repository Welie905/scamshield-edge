"""Generate a crisp multi-resolution Windows app icon (assets/scamshield.ico) using Pillow."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT_ICO = ROOT / "assets" / "scamshield.ico"
OUT_PNG = ROOT / "assets" / "scamshield_icon.png"


def generate_icon() -> None:
    OUT_ICO.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark navy background badge
    draw.rounded_rectangle([(12, 12), (244, 244)], radius=52, fill=(15, 41, 66, 255), outline=(56, 189, 248, 255), width=8)

    # Shield polygon
    shield = [
        (128, 44),
        (198, 72),
        (192, 142),
        (128, 212),
        (64, 142),
        (58, 72),
    ]
    draw.polygon(shield, fill=(14, 116, 144, 255), outline=(125, 211, 252, 255))

    # Inner shield highlight
    inner = [
        (128, 58),
        (184, 80),
        (179, 138),
        (128, 196),
        (77, 138),
        (72, 80),
    ]
    draw.polygon(inner, fill=(15, 41, 66, 235))

    # Crisp emerald check mark inside shield
    draw.line([(96, 128), (118, 152), (164, 102)], fill=(52, 211, 153, 255), width=16, joint="curve")

    img.save(OUT_PNG, format="PNG")
    img.save(OUT_ICO, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"[OK] Icon generated -> {OUT_ICO} ({OUT_ICO.stat().st_size} bytes)")


if __name__ == "__main__":
    generate_icon()
