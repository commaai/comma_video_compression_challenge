import sys
import brotli, numpy as np, torch
import torch.nn.functional as F
from frame_utils import camera_size
from .model import Painter

src, dst = sys.argv[1], sys.argv[2]
data = brotli.decompress(open(src, "rb").read())
spot = 0

def read(shape, kind):
    global spot
    count = int(np.prod(shape))
    out = np.frombuffer(data, kind, count, spot).reshape(shape)
    spot += out.nbytes
    return torch.from_numpy(out.astype(np.float32))

def unsqueeze(shape):
    dim = 0 if len(shape) == 4 else 1
    scale = read([n if d == dim else 1 for d, n in enumerate(shape)], np.float32)
    return read(shape, np.int8) * scale

count = int(np.frombuffer(data, np.uint16, 1, 0)[0])
spot = 2
codes = unsqueeze([count, 28])
net = Painter().eval()
weights = {}
for name, t in net.state_dict().items():
    shape = list(t.shape)
    weights[name] = read(shape, np.float16) if len(shape) == 1 else unsqueeze(shape)
net.load_state_dict(weights)

W, H = camera_size
with torch.inference_mode(), open(dst, "wb") as f:
    for i in range(0, count, 8):
        x = net(codes[i:i+8]).view(-1, 3, 384, 512)
        x = F.interpolate(x.round(), size=(H, W), mode="nearest-exact")
        f.write(x.byte().permute(0, 2, 3, 1).contiguous().numpy().tobytes())
print(f"saved {count * 2} frames")
