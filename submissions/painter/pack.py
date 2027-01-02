import sys, zipfile
from pathlib import Path
import brotli, numpy as np, torch

HERE = Path(__file__).resolve().parent
saved = torch.load(sys.argv[1], map_location="cpu")

def squeeze(t):
    # int8 with a float32 scale per channel
    dim = 0 if t.dim() == 4 else 1
    other = [d for d in range(t.dim()) if d != dim]
    scale = (t.abs().amax(dim=other, keepdim=True) / 127).clamp(min=1e-8)
    scale = scale.numpy().astype(np.float32)
    small = np.round(t.numpy() / scale).clip(-127, 127).astype(np.int8)
    return scale.tobytes() + small.tobytes()

codes = saved["codes"]
data = np.uint16(len(codes)).tobytes() + squeeze(codes)
for name, t in saved["net"].items():
    if t.dim() == 1:
        data += t.numpy().astype(np.float16).tobytes()  # biases
    else:
        data += squeeze(t)

with zipfile.ZipFile(HERE / "archive.zip", "w", zipfile.ZIP_STORED) as z:
    z.writestr("painter.bin", brotli.compress(data, quality=11))

size = (HERE / "archive.zip").stat().st_size
print(f"archive.zip: {size:,} bytes, costs {25 * size / 37545489:.3f} points")
