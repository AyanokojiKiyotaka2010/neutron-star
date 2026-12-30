import struct


def gguf_bytes(shapes, architecture="llama", padding=0):
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), 3)
    out += text("general.architecture") + struct.pack("<I", 8) + text(architecture)
    out += text("general.name") + struct.pack("<I", 8) + text("test")
    out += text("tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("b")
    for i, shape in enumerate(shapes):
        out += text(f"t{i}") + struct.pack(f"<I{len(shape)}Q", len(shape), *shape) + struct.pack("<IQ", 0, 0)
    return out + b"\0" * padding
