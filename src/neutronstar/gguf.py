"""Read a GGUF file header: parameter count and simple metadata."""
import struct

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def parse(path):
    """{'parameters': int, 'metadata': {key: str|number}}; arrays are skipped."""
    with open(path, "rb") as f:
        def read(n):
            data = f.read(n)
            if len(data) != n:
                raise ValueError("truncated GGUF file")
            return data

        u32 = lambda: struct.unpack("<I", read(4))[0]
        u64 = lambda: struct.unpack("<Q", read(8))[0]

        def skip(kind):
            if kind == 8:
                read(u64())
            elif kind == 9:
                inner, count = u32(), u64()
                if inner in SIZES:
                    read(SIZES[inner] * count)
                else:
                    for _ in range(count):
                        skip(inner)
            elif kind in SIZES:
                read(SIZES[kind])
            else:
                raise ValueError(f"unknown GGUF value type {kind}")

        def value(kind):
            if kind == 8:
                return read(u64()).decode("utf-8", "replace")
            if kind in FORMATS:
                return struct.unpack(FORMATS[kind], read(SIZES[kind]))[0]
            skip(kind)
            return None

        if read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        if u32() < 2:
            raise ValueError("unsupported GGUF version")
        tensors, keys = u64(), u64()
        metadata = {}
        for _ in range(keys):
            name = read(u64()).decode("utf-8", "replace")
            item = value(u32())
            if item is not None and len(str(item)) < 200:
                metadata[name] = item
        total = 0
        for _ in range(tensors):
            read(u64())
            size = 1
            for _ in range(u32()):
                size *= u64()
            read(12)
            total += size
        return {"parameters": total, "metadata": metadata}


def parameter_count(path):
    return parse(path)["parameters"]


def describe(path):
    info = parse(path)
    meta = info["metadata"]
    return {"parameters": info["parameters"], "architecture": meta.get("general.architecture"),
            "name": meta.get("general.name")}
