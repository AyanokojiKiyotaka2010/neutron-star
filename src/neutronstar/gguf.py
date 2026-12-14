"""Count parameters from a GGUF file header."""
import struct

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def parameter_count(path):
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

        if read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        if u32() < 2:
            raise ValueError("unsupported GGUF version")
        tensors, keys = u64(), u64()
        for _ in range(keys):
            read(u64())
            skip(u32())
        total = 0
        for _ in range(tensors):
            read(u64())
            size = 1
            for _ in range(u32()):
                size *= u64()
            read(12)
            total += size
        return total
