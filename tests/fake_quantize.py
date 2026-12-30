"""Stand-in for llama-quantize in tests: smaller levels give smaller files."""
import sys
from pathlib import Path

from gguf_fixture import gguf_bytes

padding = {"Q8_0": 2000, "Q4_K_M": 900}.get(sys.argv[3], 100)
Path(sys.argv[2]).write_bytes(gguf_bytes([(3, 4), (5,)], padding=padding))
