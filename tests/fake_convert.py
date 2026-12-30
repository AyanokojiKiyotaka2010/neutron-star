"""Stand-in for convert_hf_to_gguf.py in tests."""
import sys
from pathlib import Path

from gguf_fixture import gguf_bytes

if "bad" in sys.argv[1]:
    sys.exit("conversion exploded")
Path(sys.argv[sys.argv.index("--outfile") + 1]).write_bytes(gguf_bytes([(3, 4), (5,)], padding=4000))
