"""
E21 master weights + integer Adam (review #28; CP1B fixed the per-tensor scale).

`master` is int32 Q8 fixed point (one int8 unit = 256); before every forward/backward pass a
per-tensor power-of-two scale is derived from that tensor's max (`p2_scale_from_max`) and `master`
is rounded right by k bits to int8. Adam's m / v are int64; the update only uses integer add,
multiply, shift and integer sqrt -> bit-identical across devices.

[CP1B] `quantize_master` used to be a fixed `master >> 8` (constant k): once the weights grew they hit
the int8 rail and the whole net saturated (CP1_REPORT section 4). Now k is recomputed every step from
the tensor's max, so int8 always uses the full [-127, 127] range and the real weight resolution moves
with the magnitude (the same idea as the research `qw()` per forward); master is no longer clamped to
+-127*256.

selftest: python int_master.py  -- same training on CPU and CUDA; the state hashes must match.
"""
import hashlib
import struct

import torch

FRAC = 8                 # 主权重比 int8 多 8 位小数
LR_Q = 1 << 20           # lr 定点：lr = lr_q / 2^20；1e-3 ≈ 1049
B1_Q, B2_Q = 900, 999    # beta1 = 0.9, beta2 = 0.999
EPS = 1
SEED_UPD = 0x6C8E9CF5      # [Claude 12-06 第八轮] 更新量随机舍入的种子
M_FRAC = 8               # [Claude 12-05 第七轮] Adam 一阶矩 m 的小数位 (m 以 g 的 2^-8 为单位)
V_FRAC = 8               # [Claude 12-05 第七轮] 二阶矩 v 的小数位 (v 以 g^2 的 2^-8 为单位; 必须是偶数)


def p2_scale_from_max(max_abs: int) -> int:
    """最小 k，使 2^k >= max_abs/127。纯整数，max 与顺序无关。"""
    v = (int(max_abs) + 126) // 127
    k = 0
    while (1 << k) < v:
        k += 1
    return k


def quantize_master_k(master: torch.Tensor, k: int) -> torch.Tensor:
    """int32 Q8 主权重 -> int8, 用给定的移位 k (q = round(master / 2^k))。纯整数 + floor。"""
    if k <= 0:
        q = master.to(torch.int32)
    else:
        q = torch.div(master + (1 << (k - 1)), 1 << k, rounding_mode="floor").to(torch.int32)
    return q.clamp(-127, 127).to(torch.int8)


def quantize_master(master: torch.Tensor) -> tuple[torch.Tensor, int]:
    """int32 Q8 主权重 -> (int8 权重, k): per-tensor、per-step 的 2 的幂 scale。

    q = round(master / 2^k), k = p2_scale_from_max(max|master|)，所以 |q| <= 127：int8 永远用满
    整个范围。一个 int8 单位的真实权重 = 2^(k - FRAC)（相对该张量的初始化单位，见 nn_int.Model.kw0）。
    """
    k = p2_scale_from_max(int(master.abs().max()))
    return quantize_master_k(master, k), int(k)


def isqrt(v: torch.Tensor) -> torch.Tensor:
    """int64 整数平方根：IEEE 正确舍入的 float64 sqrt 做初值，再用整数 Newton 迭代两次。"""
    s = torch.round(torch.sqrt(v.to(torch.float64))).to(torch.int64)
    s = torch.where(s > 0, (s + torch.div(v, s.clamp_min(1), rounding_mode='floor')) >> 1, s)
    s = torch.where(s > 0, (s + torch.div(v, s.clamp_min(1), rounding_mode='floor')) >> 1, s)
    return s


class IntMaster:
    """int32 定点主权重 + 整数 Adam。"""

    def __init__(self, shapes: dict, seed: int = 0, device: str = 'cpu'):
        self.device = device
        self.master, self.m, self.v = {}, {}, {}
        idx_all = 0
        for name, shape in shapes.items():
            n = 1
            for d in shape:
                n *= d
            idx = torch.arange(idx_all, idx_all + n, dtype=torch.int64, device=device)
            idx_all += n
            h = _mix32((idx + (seed * 0x9E3779B9 & 0xFFFFFFFF)) & 0xFFFFFFFF)
            q = ((h % 255) - 127).to(torch.int32)                     # int8 量级
            self.master[name] = (q.reshape(shape) << FRAC).contiguous()
            self.m[name] = torch.zeros(shape, dtype=torch.int64, device=device)
            self.v[name] = torch.zeros(shape, dtype=torch.int64, device=device)

    def quantized(self) -> dict:
        """{name: (int8 权重, k)} —— k 每步按该张量 max 重算（见 quantize_master）。

        [CP1B] 全部 max 一次 stack 后 tolist()，只做 1 次 host 同步（原来每张量一次 .item()，
        55 个张量 × 每步 = 55 次 GPU sync，实测是 train_step 里最大的一笔开销）。
        """
        names = list(self.master)
        if not names:
            return {}
        mxs = torch.stack([self.master[n].abs().max() for n in names]).tolist()
        out = {}
        for i, n in enumerate(names):
            k = p2_scale_from_max(mxs[i])
            out[n] = (quantize_master_k(self.master[n], k), int(k))
        return out

    def adam_step(self, grads: dict, lr_q: int = 1049, sr_salt=None) -> None:
        """grads: dL/d(master)（master 单位，已含 1/2^k 链式因子）。整数 Adam，无浮点除法/开方。"""
        for n, g in grads.items():
            # [Claude 12-05 第七轮] m 和更新量原来用 floor (//): 负的 m 卡在 -1 永不衰减, 负的小更新被取成 -1,
            # 于是权重每步系统性地往正方向漂 1 个单位 (梯度为 0 的元素也一样)。梯度被放大几千倍时看不出来,
            # 反向雅可比修好后梯度整数只有个位数, 这个偏差就主导了训练 (r7/r7bc 发散)。改成向零截断: 正负对称。
            # v 非负, floor == trunc, 不变。
            # m 另带 M_FRAC 位小数: 只截断不加小数位时, 0.1*g < 1 的梯度会被整个吞掉 (|g| < 10 的死区)。
            # 余量: |g| <= 2^26 -> m <= 2^34, 900*m < 2^44; m*lr_q <= 2^34 * 2^18 = 2^52 < 2^63。
            # v 另带 V_FRAC 位小数: 否则 0.001*g^2 < 1 (|g| < 32) 时 v 一直是 0, 分母退化成 EPS, 步长放大 |g| 倍。
            # 写成 v - v//1000 + g^2*2^V_FRAC//1000 (不出现 999*v): |g| <= 2^26 -> g^2*2^8 <= 2^60, v < 2^62。
            # s = isqrt(v) 的单位是 g * 2^(V_FRAC/2); m/sqrt(v) = m_Q / (s_Q * 2^(M_FRAC - V_FRAC/2))。
            g = g.to(torch.int64)
            self.m[n] = torch.div(B1_Q * self.m[n] + (1000 - B1_Q) * (g << M_FRAC), 1000, rounding_mode='trunc')
            self.v[n] = self.v[n] - self.v[n] // 1000 + ((g * g) << V_FRAC) * (1000 - B2_Q) // 1000
            s = isqrt(self.v[n]) + EPS
            if sr_salt is None:
                self.master[n] -= torch.div(self.m[n] * lr_q, s * (1000 << (M_FRAC - V_FRAC // 2)),
                                            rounding_mode='trunc').to(torch.int32)
            else:
                # [Claude 12-06 第八轮] 更新量随机舍入 (Model(sr_update=True)): 向零截断时 |更新| < 1 个 master 单位
                # 整个丢掉, r7d_nobc f600 实测偏置张量 10-27% 的元素每步更新为 0、总体丢 2.4% 的步长 (且都偏向 0)。
                # 先多算 8 位小数 (m*lr_q <= 2^52, <<8 <= 2^60), 再按 (SEED_UPD, salt, 下标) 的计数器哈希无偏舍入。
                u = torch.div((self.m[n] * lr_q) << 8, s * (1000 << (M_FRAC - V_FRAC // 2)), rounding_mode='trunc')
                fl = torch.div(u, 256, rounding_mode='floor')
                idx = torch.arange(u.numel(), dtype=torch.int64, device=u.device).view(u.shape)
                base = (SEED_UPD * 0x9E3779B9 + int(sr_salt) * 0x85EBCA6B) & 0xFFFFFFFF
                thr = _mix32((idx + base) & 0xFFFFFFFF) & 255
                self.master[n] -= (fl + ((u - (fl << 8)) > thr).to(torch.int64)).to(torch.int32)

    def state_hash(self) -> str:
        h = hashlib.sha256()
        for n in sorted(self.master):
            h.update(n.encode())
            for t in (self.master[n], self.m[n], self.v[n]):
                h.update(t.cpu().numpy().tobytes())
        return h.hexdigest()


def _mix32(x: torch.Tensor) -> torch.Tensor:
    """murmur3 fmix32，纯 32 位整数（torch int64 内非负，右移即逻辑右移）。"""
    z = (x + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (z ^ (z >> 16)) & 0xFFFFFFFF


def _selftest(device: str) -> str:
    """二次目标 f(x)=sum((x-t)^2)：梯度 2(x-t)，整数 Adam 应该让 f 单调下降。"""
    shapes = {'a': (7,), 'b': (3, 5)}
    M = IntMaster(shapes, seed=0, device=device)
    target = {n: torch.full(s, 40, dtype=torch.int32, device=device) << FRAC for n, s in shapes.items()}
    prev = None
    for step in range(200):
        grads = {n: 2 * (M.master[n] - target[n]) // 256 for n in shapes}
        M.adam_step(grads, lr_q=1 << 14)
        loss = sum(int(((M.master[n] - target[n]) ** 2).sum().item()) for n in shapes)
        if prev is not None and loss > prev:
            raise SystemExit(f'{device}: loss increased at step {step}: {prev} -> {loss}')
        prev = loss
    return M.state_hash()


if __name__ == '__main__':
    h_cpu = _selftest('cpu')
    print('cpu  hash', h_cpu[:16])
    if torch.cuda.is_available():
        h_gpu = _selftest('cuda')
        print('cuda hash', h_gpu[:16])
        print('CPU == CUDA:', h_cpu == h_gpu)
        raise SystemExit(0 if h_cpu == h_gpu else 1)
    print('no cuda')
