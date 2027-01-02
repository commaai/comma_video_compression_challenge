import torch
import torch.nn as nn


class Grow(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear")
        self.conv = nn.Conv2d(inp, out, 3, padding=1)
        self.short = nn.Conv2d(inp, out, 1) if inp != out else nn.Identity()

    def forward(self, x):
        x = self.up(x)
        return torch.sin(self.conv(x) + self.short(x))


class Painter(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Linear(28, 32 * 6 * 8)
        self.grow = nn.Sequential(
            Grow(32, 64),
            Grow(64, 64),
            Grow(64, 64),
            Grow(64, 48),
            Grow(48, 32),
            Grow(32, 24),
        )
        self.last = nn.Conv2d(24, 6, 3, padding=1)

    def forward(self, code):
        x = self.start(code)
        x = x.view(-1, 32, 6, 8)
        x = self.grow(x)
        x = self.last(x)
        return torch.sigmoid(x) * 255


if __name__ == "__main__":
    net = Painter()
    print(net(torch.randn(1, 28)).shape)
    print(sum(p.numel() for p in net.parameters()))
