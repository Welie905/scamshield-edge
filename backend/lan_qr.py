"""LAN IP discovery & inline QR code generator for the Mobile Edge Companion (PWA)."""

from __future__ import annotations

import base64
import io
import socket

import qrcode


def get_lan_ip() -> str:
    """Discover local Wi-Fi/Ethernet IPv4 address without sending external packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip and not host_ip.startswith("127."):
            return host_ip
    except Exception:
        pass
    return "127.0.0.1"


def build_qr_png_b64(url: str) -> str:
    qr = qrcode.QRCode(version=2, box_size=7, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f2942", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
