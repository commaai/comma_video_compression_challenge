"""
[Claude 12-06 CP2] Fast training step for nn_int.Model -- bit-identical to the reference (same state hash).

Why the step was rewritten instead of speeding up the reference in place:
  * the reference does ~3,000 eager small ops and one host sync per layer per step (OBS .item(), the
    _grad_q max, the weight k): 0.53 s/step on the 5080, while the T4 budget is 0.128 s/step (about
    34 ms on the 5080, from the measured T4/5080 ratio on the same workload).
  * to fit the budget: (1) zero host syncs inside a step, so the whole step can be captured as one
    CUDA Graph (removes CPU launch overhead); (2) fuse the hot integer kernels (torch.compile/Triton;
    integer math is unchanged by fusion).

Conventions (the basis for bit-identity with the reference):
  * frame-constant exponents (ka / kadd / wb) stay Python ints; the per-step weight exponent k (and the
    shifts / sb / gradient exponent kg derived from it) are int64 scalars on the GPU, and 2^e is built
    directly from the IEEE bit pattern (_pow2), exactly.
  * one rounding formula, floor(x * 2^-s + 1/2): for integer-valued float64 with |x| < 2^52 this is
    bit-identical to the reference int64 floor((x + 2^(s-1)) >> s) (s > 0) / x << -s (s <= 0).
  * no autograd in the backward, but every floating-point operation matches the autograd path through
    the reference: multiply by a power of two (exact), clamp mask (endpoints included), the same single
    multiply in act_grad; multiple gradient paths into one tensor are left-folded in autograd's arrival
    order (a8 is shared by 6 v_mix: v_mix5's gradient arrives first -> ((g5 + g4) + g3) + ...). The
    loss tail (log_softmax/gather) still uses autograd unchanged.
  * OBS (per-layer exponents needed for this frame) is accumulated on the GPU (max for need, sums for
    nclip/numel) and merged into self.obs once at the frame boundary; update_act_scales then runs as-is.

usage: m = FastModel(width=48, seed=0, device='cuda', wide=8, wide_out=True, lr=2e-3)  (same args as Model)
       m.train_step(tin, cin, target, weight)  -- same signature and result as Model.train_step.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import nn_int as N
    import int_master as IM
    from int_master import FRAC
except ImportError:                      # 以包方式导入时
    from . import nn_int as N
    from . import int_master as IM
    from .int_master import FRAC

F64 = torch.float64
_NEG = -(1 << 40)                        # OBS need 的 "无观测" 哨兵


# ---------------------------------------------------------------- 精确的标量/张量小工具
def _pow2(e):
    """2^e 的 float64 张量 (e: int64 张量, -1022 <= e <= 1023), 直接拼 IEEE 位模式 -> 精确。"""
    return ((e.to(torch.int64) + 1023) << 52).view(F64)


def _bitlen(v):
    """int64 张量 (0 <= v < 2^53) 的 bit_length: frexp 精确 (v = m 2^e, 0.5 <= m < 1 -> e)。"""
    return torch.frexp(v.to(F64))[1].to(torch.int64)


def _p2k(mx):
    """int_master.p2_scale_from_max 的张量版: 最小 k 使 2^k >= ceil(mx/127)。"""
    v = torch.div(mx + 126, 127, rounding_mode='floor')
    return torch.where(v > 1, _bitlen((v - 1).clamp_min(0)), torch.zeros_like(v))


def _clr(mx):
    """nn_int._ceil_log2_ratio(mx, 127) 的张量版。"""
    v = torch.div(mx + 126, 127, rounding_mode='floor')
    return torch.where(mx > 127, _bitlen((v - 1).clamp_min(0)), torch.zeros_like(mx))


def _rnd(x, s):
    """round-half-up(x / 2^s), s 是 Python int (帧内静态); 与 nn_int._rq_i64 逐位相同 (x 整数值 float64)。"""
    if s == 0:
        return x
    return torch.floor(x * (2.0 ** -s) + 0.5)


# ---------------------------------------------------------------- 梯度量化 (融合核)
_C1 = (N.SEED_GRAD * 0x9E3779B9) & 0xFFFFFFFF


def _sr_core(g, s2, base):
    """t = floor(g * 2^(8-k) + 1/2) -> 按 (base, 下标) 的 murmur 哈希无偏舍掉低 8 位 -> int8 值 (float64)。
    与 nn_int._grad_q2 / stoch_round 逐位相同 (下标 = 逻辑 C 顺序, 同 reshape(-1))。"""
    t = torch.floor(g * s2 + 0.5).to(torch.int64)
    fl = torch.div(t, 256, rounding_mode='floor')
    frac = t - fl * 256
    idx = torch.arange(t.numel(), dtype=torch.int64, device=t.device).view(t.shape)
    z = (idx + base) & 0xFFFFFFFF
    z = (z + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    thr = (z ^ (z >> 16)) & 255
    return (fl + (frac > thr).to(torch.int64)).clamp(-127, 127).to(F64)


_sr_compiled = None


def _sr(g, s2, base):
    global _sr_compiled
    if g.is_cuda and N.FAST32:
        if _sr_compiled is None:
            _sr_compiled = torch.compile(_sr_core, dynamic=False)
        return _sr_compiled(g, s2, base)
    return _sr_core(g, s2, base)


def _grad_q(g, salt, step):
    """nn_int._grad_q2 的无同步版: 返回 (int8 尾数 float64, 指数 kg int64 张量)。step 是 int64 张量。"""
    mf = g.abs().max()
    mant, ex = torch.frexp(mf)
    ex = ex.to(torch.int64)
    k = torch.where(mant > 0.9921875, ex - 6, ex - 7).clamp(-480, 480)
    k = torch.where(mf == 0, torch.zeros_like(k), k)
    se = (int(salt) * 7919 + step) & 0xFFFFFF
    base = (_C1 + se * 0x85EBCA6B) & 0xFFFFFFFF
    return _sr(g, _pow2(8 - k), base), k


# ---------------------------------------------------------------- 前向卷积: fp32 核心 + 融合收尾
def _core32(x, w, dil, groups):
    """nn_int._conv2d_f32 的同一算法, 但输出留在 fp32 (整数值, 精确; 收尾核里再升 float64)。"""
    x, w = x.to(torch.float32), w.to(torch.float32)
    N_, C, H_, W_ = x.shape
    O, Cg, kh, kw = w.shape
    N._f32_guard(Cg * kh * kw)
    oh, ow = H_ - dil * (kh - 1), W_ - dil * (kw - 1)
    out = None
    for k in range(kh):
        for l in range(kw):
            p = x[:, :, k * dil:k * dil + oh, l * dil:l * dil + ow]
            if groups == C:
                t = p * w[:, 0, k, l].view(1, C, 1, 1)
            else:
                t = torch.matmul(w[:, :, k, l], p.reshape(N_, C, -1)).reshape(N_, O, oh, ow)
            out = t if out is None else out + t
    return out


def _ash(x, sh):
    """int64 的舍入移位 round-half-up(x / 2^sh), sh 是 int64 标量张量 (可正可负):
    sh > 0: (x + 2^(sh-1)) >> sh (算术右移 = floor); sh <= 0: x << -sh。与 nn_int._rq_i64 逐位相同。"""
    sp = sh.clamp_min(1)
    sn = (-sh).clamp_min(0)
    one = torch.ones_like(sp)
    return torch.where(sh > 0, (x + torch.bitwise_left_shift(one, sp - 1)) >> sp, torch.bitwise_left_shift(x, sn))


def _epi_core(acc, bterm, sh, lim: int, mode: int, tab, o16: bool = False):
    """卷积收尾 (一个融合核, 全整数): + 偏置 -> 舍入移位 -> OBS 的 max / 裁剪数 -> clamp -> (GELU 查表)。
    只用 int64 加法/移位/比较 (T4 的 float64 只有 fp32 的 1/32, 整数加移位便宜得多)。
    mode 0: 无 GELU; 1: int8 GELU 表; 2: act16 插值。返回 (输出 fp32, 反向查导数表的下标 uint8, max, 裁剪数)。"""
    rau = _ash(acc.to(torch.int64) + bterm, sh)
    ra = rau.abs()
    mx = ra.max()
    nc = (ra > lim).sum()
    y = rau.clamp(-lim, lim)
    if mode == 0:                                            # o16: 输出只喂卷积 (|y| <= 127, fp16 精确)
        return y.to(torch.float16 if o16 else torch.float32), y, mx, nc
    if mode == 1:
        gi = y + 128
        return tab[gi].to(torch.float32), gi.to(torch.uint8), mx, nc
    xi = y.to(torch.int32)
    j = torch.div(xi, 16, rounding_mode='floor').clamp(-2048, 2047)
    f = xi - j * 16
    i = j + 2048
    t0, t1 = tab[i], tab[i + 1]
    out = (t0 + torch.div((t1 - t0) * f + 8, 16, rounding_mode='floor')).to(torch.float32)
    q = torch.div(xi + 128, 256, rounding_mode='floor').clamp(-127, 127)
    return out, (q + 128).to(torch.uint8), mx, nc


def _gelu_tail(y, mode: int, tab, o16: bool):
    """收尾的 GELU 部分 (y: clamp 后的整数值, 任意 dtype)。返回 (输出, 反向查导数表的下标 uint8)。"""
    if mode == 0:
        return y.to(torch.float16 if o16 else torch.float32), y
    xi = y.to(torch.int32)
    if mode == 1:
        gi = xi + 128
        return tab[gi].to(torch.float32), gi.to(torch.uint8)
    j = torch.div(xi, 16, rounding_mode='floor').clamp(-2048, 2047)
    f = xi - j * 16
    i = j + 2048
    t0, t1 = tab[i], tab[i + 1]
    out = (t0 + torch.div((t1 - t0) * f + 8, 16, rounding_mode='floor')).to(torch.float32)
    q = torch.div(xi + 128, 256, rounding_mode='floor').clamp(-127, 127)
    return out, (q + 128).to(torch.uint8)


_B24, _B25, _B50 = float(1 << 24), float(1 << 25), 1 << 50


def _epi_prep_core(acc, bt, sh, lim: int):
    """[T4] 收尾的逐通道准备 (int64 只在 (C,) 小向量上): 舍入移位 rau(a) = round_half_up((a + bt) / 2^sh) 在每个通道里
    随累加值 a 单调不减, 所以
      * OBS 的 max|rau| 只看每通道 a 的 max / min 两点 (int64 精确, 与参考同一公式 _ash);
      * |rau| > lim 等价于 a >= T_hi 或 a <= T_lo (每通道两个阈值, int64 精确);
      * 不裁剪的元素用三种移位情形在 fp32 里精确算 (见 _epi32_core)。
    acc: fp32 整数值 (|a| < 2^23, 由 _f32_guard 保证); bt: (1,C,1,1) int64 偏置项; sh: int64 标量。
    超出前提 (|bt| >= 2^50 或 |sh| > 40) 时 bad = 1 (帧边界检查并报错, 不会悄悄算错)。"""
    amax = acc.amax(dim=(0, 2, 3)).to(torch.int64)
    amin = acc.amin(dim=(0, 2, 3)).to(torch.int64)
    b = bt.view(-1)
    mx = torch.maximum(_ash(amax + b, sh).abs(), _ash(amin + b, sh).abs()).max()
    bad = ((b.abs() >= _B50).any() | (sh > 40) | (sh < -40)).to(torch.int64)
    s = sh.clamp(-40, 40)
    sp = s.clamp_min(1)
    n = (-s).clamp_min(0)
    one = torch.ones_like(sp)
    c = b + torch.bitwise_left_shift(one, sp - 1)                       # sh > 0: c = bt + 2^(sh-1)
    cq = c >> sp
    cr = c - torch.bitwise_left_shift(cq, sp)                          # 0 <= cr < 2^sh
    pos = s > 0
    thi = torch.where(pos, torch.bitwise_left_shift(one * (lim + 1), sp) - c, (lim >> n) + 1 - b)
    tlo = torch.where(pos, -torch.bitwise_left_shift(one * lim, sp) - c - 1, -(lim >> n) - 1 - b)
    t0 = -cr
    t1 = torch.bitwise_left_shift(one, sp) - cr

    def f32(v, bound):
        return v.clamp(-int(bound), int(bound)).to(torch.float32).view(1, -1, 1, 1)
    mul = ((127 - s).to(torch.int32) << 23).view(torch.float32)         # 2^-sh, 拼 IEEE 位模式 (精确; exp2 是近似指令)
    pack = (f32(thi, _B25), f32(tlo, _B25), f32(cq, _B24), f32(cr, _B24), f32(t0, _B25), f32(t1, _B25),
            f32(b, _B24), mul)
    return pack, mx, bad


def _epi32_core(acc, pack, sh, lim: int, mode: int, tab, o16: bool):
    """[T4] 收尾的逐元素部分, 只用 fp32 / int32 (T4 上 int64 是模拟的, 原版收尾 1.3 ms/层)。
    不裁剪的元素 (|rau| <= lim) 三种情形都精确:
      sh <= 0 : rau = (a + bt) * 2^-sh        (结果 |.| <= lim, 两个精确整数相加、乘 2 的幂 -> 精确)
      1..22   : rau = cq + floor((a + cr) * 2^-sh), c = bt + 2^(sh-1) = cq 2^sh + cr  (|a + cr| < 2^24)
      >= 23   : floor((a + cr) / 2^sh) in {-1,0,1} -> cq - 1 + [a >= -cr] + [a >= 2^sh - cr]
    裁剪的元素用阈值判定 (a >= T_hi -> +lim, a <= T_lo -> -lim)。与 _epi_core 的 int64 结果逐位相同。"""
    thi, tlo, cq, cr, t0, t1, b, mul = pack
    a = acc
    r1 = (a + b) * mul
    r2 = cq + torch.floor((a + cr) * mul)
    r3 = cq - 1.0 + (a >= t0).to(torch.float32) + (a >= t1).to(torch.float32)
    rin = torch.where(sh <= 0, r1, torch.where(sh <= 22, r2, r3))
    hi = a >= thi
    lo = a <= tlo
    y = torch.where(hi, float(lim), torch.where(lo, -float(lim), rin))
    nc = hi.sum() + lo.sum()
    out, gidx = _gelu_tail(y, mode, tab, o16)
    return out, gidx, nc


_epi_compiled = None
_EPI64 = __import__('os').environ.get('NN_FAST_EPI64', '0') == '1'     # 1 = 用原 int64 收尾 (对照)


def _epi(acc, bterm, sh, lim, mode, tab, o16=False, guard=None):
    global _epi_compiled
    if not (acc.is_cuda and N.FAST32):
        return _epi_core(acc, bterm, sh, lim, mode, tab, o16)
    if _EPI64:
        if _epi_compiled is None:
            _epi_compiled = torch.compile(_epi_core, dynamic=False)
        return _epi_compiled(acc, bterm, sh, lim, mode, tab, o16)
    pack, mx, bad = _epi_prep(acc, bterm, sh, lim)
    if guard is not None:
        guard.add_(bad)
    out, gidx, nc = _epi32(acc, pack, sh, lim, mode, tab, o16)
    return out, gidx, mx, nc


def _add_fwd_core(x, y, sx, sy, spost, lim: int):
    """残差加 (nn_int._add_k / _add_w 的合并口径), 全整数: 两个操作数舍入移位对齐后 int64 相加,
    OBS 取未裁剪和的 max / 裁剪数, (_add_k 才有的) 再对齐到 kout, clamp。输出 fp32 (整数, 精确) + clamp 掩码。
    sx/sy/spost: int64 标量张量 (不让 torch.compile 按常数特化)。"""
    s = _ash(x.to(torch.int64), sx) + _ash(y.to(torch.int64), sy)
    ra = s.abs()
    mx = ra.max()
    nc = (ra > lim).sum()
    s2 = _ash(s, spost)
    return s2.clamp(-lim, lim).to(torch.float32), (s2 >= -lim) & (s2 <= lim), mx, nc


def _to8_fwd_core(x, sh):
    a = _ash(x.to(torch.int64), sh)
    return a.clamp(-127, 127).to(torch.float16), (a >= -127) & (a <= 127)   # 只喂卷积: fp16 精确


def _mask_scale_core(g, m, f):
    """clamp 的反向 (含端点的掩码) 再乘对齐的 2 的幂 (精确)。"""
    return torch.where(m, g, torch.zeros_like(g)) * f


def _gmax_core(g, tab, gidx):
    """卷积输出梯度的 max|.| (有 GELU 时先乘 gelu' 表, 与参考版同一次乘法)。"""
    gg = g * tab[gidx.to(torch.int64)] if tab is not None else g
    return gg.abs().max()


def _gsr_core(g, tab, gidx, s2, base):
    """梯度量化: (gelu' 乘法) -> floor(gg * 2^(8-k) + 1/2) -> 计数器哈希无偏舍掉低 8 位 -> int8 值 (fp32)。"""
    gg = g * tab[gidx.to(torch.int64)] if tab is not None else g
    t = torch.floor(gg * s2 + 0.5).to(torch.int64)
    fl = torch.div(t, 256, rounding_mode='floor')
    frac = t - fl * 256
    idx = torch.arange(t.numel(), dtype=torch.int64, device=t.device).view(t.shape)
    z = (idx + base) & 0xFFFFFFFF
    z = (z + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    thr = (z ^ (z >> 16)) & 255
    q = (fl + (frac > thr).to(torch.int64)).clamp(-127, 127)
    return q.to(torch.float16), q.sum(dim=(0, 2, 3)).to(F64)      # int8 值 fp16 精确; 偏置梯度的整数和顺带算出


def _dw_fwd_core(x, w, dil: int, pad: tuple):
    """depthwise 卷积 (padding 在核内, 逐 tap 广播乘加, fp32 精确), 输出 fp32 累加值 (收尾另做)。"""
    xp = F.pad(x.to(torch.float32), pad)
    N_, C, H_, W_ = xp.shape
    kh, kw = w.shape[2], w.shape[3]
    oh, ow = H_ - dil * (kh - 1), W_ - dil * (kw - 1)
    acc = None
    for k in range(kh):
        for l in range(kw):
            t = xp[:, :, k * dil:k * dil + oh, l * dil:l * dil + ow] * w[:, 0, k, l].view(1, C, 1, 1)
            acc = t if acc is None else acc + t
    return acc


def _dw_gw_core(x, g, dil: int, kh: int, kw: int, pad: tuple):
    """depthwise 权重梯度: 每个 tap 沿 (h,w) 每 _SEG 项一段 fp32 求和 (精确), 段间与 batch 间 float64。"""
    xp = F.pad(x.to(torch.float32), pad)
    g = g.to(torch.float32)
    N_, C, oh, ow = g.shape
    S = (oh * ow) // N._SEG
    outs = []
    for k in range(kh):
        for l in range(kw):
            p = xp[:, :, k * dil:k * dil + oh, l * dil:l * dil + ow]
            part = (p * g).reshape(N_, C, S, N._SEG).sum(-1)
            outs.append(part.to(F64).sum(dim=(0, 2)))
    return torch.stack(outs, 1).view(C, 1, kh, kw)


def _dw_gi_core(g, w, dil: int, pad: tuple, jac, prev):
    """depthwise 输入梯度 (逐 tap 平移累加, fp32 精确) -> 去 padding -> float64 * 2^(kg-shift) -> 累加到 prev。"""
    g = g.to(torch.float32)
    N_, C, oh, ow = g.shape
    kh, kw = w.shape[2], w.shape[3]
    dx = None
    for k in range(kh):
        for l in range(kw):
            t = F.pad(g * w[:, 0, k, l].view(1, C, 1, 1), (l * dil, (kw - 1 - l) * dil, k * dil, (kh - 1 - k) * dil))
            dx = t if dx is None else dx + t
    lft, r, tp, bm = pad
    dx = dx[:, :, tp:dx.shape[2] - bm, lft:dx.shape[3] - r]
    out = dx.to(jac.dtype) * jac
    return out if prev is None else prev + out


def _scale_acc_core(dx, jac, prev):
    out = dx.to(jac.dtype) * jac                 # 梯度精度跟着 jac 的 dtype (float64; grad32 时 fp32)
    return out if prev is None else prev + out


def _scale_max_core(dx, jac):
    """同 _scale_acc (prev 为空), 顺带算下游卷积反向要的 max|.| (该张量只有这一个使用者, 已是最终梯度)。"""
    out = dx.to(jac.dtype) * jac
    return out, out.abs().max()


def _add_bwd_core(g, m, fx, fy, px, py, tab, gidx):
    """残差加的反向: 两个操作数的梯度一个核里出 (g / 掩码只读一次), 各自累加到已有梯度 (左折叠);
    y 是单一使用者的卷积输出时顺带算它的卷积反向要的 max|gy * gelu'| (与 _gmax 同一公式)。"""
    gm = torch.where(m, g, torch.zeros_like(g))
    gx = gm * fx
    gy = gm * fy
    if px is not None:
        gx = px + gx
    if py is not None:
        gy = py + gy
    gg = gy * tab[gidx.to(torch.int64)] if tab is not None else gy
    return gx, gy, gg.abs().max()


def _mask_scale_acc_core(g, m, f, prev):
    out = torch.where(m, g, torch.zeros_like(g)) * f
    return out if prev is None else prev + out


torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def _bmm16(a, b):
    """fp16 tensor core GEMM, fp32 累加/输出。输入是 |v| <= 127 的整数 (fp16 精确), 乘积 <= 16129 在 fp32 里精确,
    每个输出的部分和 < 2^24 (调用方保证: 求和维 K * 127^2 < 2^24) -> 与求和顺序/分块无关, 结果与 fp32 / float64 逐位相同。"""
    return torch.bmm(a.to(torch.float16), b.to(torch.float16), out_dtype=torch.float32)


def _mm_left(wm, X):
    """(O, K) @ (N, K, L) -> (N, O, L), fp32 精确 (K * 127^2 < 2^24)。"""
    N._f32_guard(wm.shape[1])
    return _bmm16(wm.expand(X.shape[0], *wm.shape), X)


def _gw_seg(X, G):
    """权重梯度 sum_{n,l} G[n,o,l] X[n,k,l]: 求和维 L 按 _SEG 分段 (跨步视图), 段内 fp16 tensor core / fp32 累加精确,
    段间/样本间 float64。X (N,K,L), G (N,O,L), 都是 |v| <= 127 的整数。返回 (O, K) float64。"""
    N_, K, L = X.shape
    O = G.shape[1]
    assert L % N._SEG == 0
    N._f32_guard(N._SEG)
    S = L // N._SEG
    out = None
    for n in range(N_):
        A = G[n].reshape(O, S, N._SEG).permute(1, 0, 2)          # (S, O, SEG)
        Bm = X[n].reshape(K, S, N._SEG).permute(1, 2, 0)         # (S, SEG, K)
        r = _bmm16(A, Bm).to(F64).sum(0)
        out = r if out is None else out + r
    return out


def _gw_1x1(x, g):
    """1x1 卷积权重梯度: 每个样本一次 batched GEMM, 求和维 L 按 _SEG 分段 (跨步视图, 不拷贝), fp32 段内精确,
    段间/样本间 float64。x (N,C,H,W), g (N,O,H,W), 都是 fp32 整数值 (|v| <= 127)。"""
    N_, C = x.shape[:2]
    O = g.shape[1]
    L = x.shape[2] * x.shape[3]
    assert L % N._SEG == 0 and x.is_contiguous() and g.is_contiguous()
    S = L // N._SEG
    out = None
    for n in range(N_):
        A = g[n].reshape(O, S, N._SEG).permute(1, 0, 2)          # (S, O, SEG)
        Bm = x[n].reshape(C, S, N._SEG).permute(1, 2, 0)         # (S, SEG, C)
        r = torch.bmm(A, Bm).to(F64).sum(0)
        out = r if out is None else out + r
    return out.view(O, C, 1, 1)


_COMPILED = {}
# [Claude 12-06 CP3] CUDA Graph 录制模式: 'global' (默认) / 'thread_local' (解码端渲染线程并发发 CUDA 调用时用)
CAPTURE_MODE = 'global'
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
# [Claude 12-07 冷启动] 逐元素核不再为每个核编译多组块大小、首次运行时逐个测速 (Inductor 默认会)。
# 块大小只影响速度, 不影响整数结果; 2 核冷启动编译 59.5 -> 46.6 s, 稳态每帧耗时不变。E21_AUTOTUNE_PW=1 恢复默认。
import os as _os
import torch._inductor.config as _ic
_ic.triton.autotune_pointwise = _os.environ.get('E21_AUTOTUNE_PW', '0') == '1'
_SCAL = {}
_ISCAL = {}


def _iscal(v, dev):
    """Python int 常数 -> 缓存的 0 维 int64 张量 (同 _scal)。"""
    key = (int(v), str(dev))
    t = _ISCAL.get(key)
    if t is None:
        t = _ISCAL[key] = torch.tensor(int(v), dtype=torch.int64, device=dev)
    return t


def _scal(f, dev):
    """Python 浮点常数 -> 缓存的 0 维 float64 张量 (不让 torch.compile 按常数值特化/重编译;
    同一组帧内指数的 eager 步先建好, 录图时只查表、不做 H2D 拷贝)。"""
    key = (float(f), str(dev))
    t = _SCAL.get(key)
    if t is None:
        t = _SCAL[key] = torch.tensor(float(f), dtype=F64, device=dev)
    return t


def _k(fn):
    """CUDA 上用 torch.compile 融合 (静态形状), 否则 eager。整数/2 的幂运算融合后结果不变。"""
    def call(*a):
        if N.FAST32 and isinstance(a[0], torch.Tensor) and a[0].is_cuda:
            c = _COMPILED.get(fn)
            if c is None:
                c = _COMPILED[fn] = torch.compile(fn, dynamic=False)
            return c(*a)
        return fn(*a)
    return call


_add_fwd, _to8_fwd, _mask_scale = _k(_add_fwd_core), _k(_to8_fwd_core), _k(_mask_scale_core)
_dw_fwd, _dw_gw, _dw_gi = _k(_dw_fwd_core), _k(_dw_gw_core), _k(_dw_gi_core)
_scale_acc, _mask_scale_acc = _k(_scale_acc_core), _k(_mask_scale_acc_core)
_scale_max, _add_bwd = _k(_scale_max_core), _k(_add_bwd_core)
_epi_prep, _epi32 = _k(_epi_prep_core), _k(_epi32_core)
_gmax, _gsr = _k(_gmax_core), _k(_gsr_core)


# ---------------------------------------------------------------- 查表 (设备上缓存)
_TAB = {}


def _tab(kind, k, dev):
    key = (kind, int(k), str(dev))
    t = _TAB.get(key)
    if t is None:
        if kind == 'act':
            t = N._act_table(int(k)).to(torch.int32)
        elif kind == 'act16':
            t = N._act16_table(int(k)).to(torch.int32)
        elif kind == 'grad32':
            t = _tab('grad', k, dev).to(torch.float32)               # D*2^-8, D <= 10 位: fp32 精确
        else:
            N.act_grad(torch.zeros(1, dtype=F64), 0)            # 触发表的构建 + sha 校验
            t = N._ACT_GRAD_TABLES[int(k)]
        t = t.to(dev)
        _TAB[key] = t
    return t


# ---------------------------------------------------------------- 模型
class FastModel(N.Model):
    """与 nn_int.Model 同状态、同结果的快路径。只覆盖训练步与 OBS 的存放; 帧边界逻辑原样继承。"""

    def __init__(self, *a, grad32=False, **kw):
        # [Claude 12-06 CP2] grad32=True: 量化点之间的反向梯度用 fp32 存/算 (默认 float64 = 与参考 Model 逐位相同)。
        # 这是新的计算口径 (结果与参考不同), 但仍逐 GPU 确定: fp32 的乘法要么乘 2 的幂 (精确), 要么 (gelu') 后面不接加法,
        # 所以 Triton 的 fma 合并不改变结果。梯度每层都会再量化成 int8, 24 位尾数远多于需要。T4 上反向显存读写减半。
        self.grad32 = bool(grad32)
        self._obs_t = {}                  # name -> int64 张量 [need, nclip, numel] (GPU 上原地累加)
        self._numel_t = {}                # name -> int64 标量张量 (元素数; 只在 eager 步里创建)
        self._guard_t = None              # 收尾快路径前提被破坏的次数 (帧边界检查)
        super().__init__(*a, **kw)        # _calibrate 用的是参考前向 (只跑一次)
        self._step_t = None               # int64 标量张量, 与 self.step 同步 (梯度随机舍入的 salt 用)
        self._step_seen = None
        self.use_graph = str(self.device).startswith('cuda')
        self._graph = None                # (key, CUDAGraph, 静态输入, 静态 ce)
        self.n_capture = 0

    # ---- OBS: GPU 累加, 用到时一次同步并入 self.obs (口径同 nn_int._obs)
    def _obs_add(self, name, kbase, mx, lim, nclip, numel):
        """kbase: Python int 或 int64 张量; mx: |rau| 的 max (int64 张量)。"""
        valid = mx > 0
        need = kbase + _clr(mx)
        rec = torch.stack([torch.where(valid, need, torch.full_like(need, _NEG)),
                           torch.where(valid, nclip, torch.zeros_like(nclip)),
                           torch.where(valid, self._numel_t[(name, numel)], torch.zeros_like(nclip))])
        o = self._obs_t.get(name)
        if o is None:
            self._obs_t[name] = o = torch.tensor([_NEG, 0, 0], dtype=torch.int64, device=rec.device)
        o.copy_(torch.stack([torch.maximum(o[0], rec[0]), o[1] + rec[1], o[2] + rec[2]]))  # 原地: CUDA Graph 可录

    def _flush_obs(self):
        if self._guard_t is not None and int(self._guard_t) != 0:
            raise RuntimeError('nn_fast: 收尾 fp32 快路径的前提被破坏 (|偏置项| >= 2^50 或 |shift| > 40), '
                               '设 NN_FAST_EPI64=1 用 int64 收尾')
        if not self._obs_t:
            return
        names = sorted(self._obs_t)
        vals = torch.stack([self._obs_t[n] for n in names]).tolist()      # 唯一的一次同步
        for n in names:                                                 # 原地清零 (缓冲区地址不变)
            self._obs_t[n].copy_(torch.tensor([_NEG, 0, 0], dtype=torch.int64))
        for n, (need, nclip, numel) in zip(names, vals):
            if numel == 0:                                              # 本帧从未有过 mx > 0
                continue
            o = self.obs.get(n)
            if o is None:
                self.obs[n] = {'need': int(need), 'nclip': int(nclip), 'numel': int(numel)}
            else:
                o['need'] = max(o['need'], int(need))
                o['nclip'] += int(nclip)
                o['numel'] += int(numel)

    def update_act_scales(self):
        self._flush_obs()
        return super().update_act_scales()

    def act_clip(self):
        self._flush_obs()
        return super().act_clip()

    def forward(self, tin, cin, wl=None):
        """整帧前向 (同 Model.forward: 无梯度、累积 OBS)。走与训练步相同的融合核, 不录图 (每帧一次)。"""
        if wl is not None:
            self._flush_obs()
            return super().forward(tin, cin, wl)
        if not self._flat_ok():
            self._flatten()
        if self._guard_t is None:
            self._guard_t = torch.zeros((), dtype=torch.int64, device=self.device)
        with torch.no_grad():
            return _Graph(self).forward(tin, cin, self._wl_fast())

    # ---- 权重: 主权重 / Adam m,v 展平成连续缓冲区 (IntMaster 的各张量改成它的视图, 状态哈希不变)
    def _flat_ok(self):
        f = getattr(self, '_flat', None)
        if f is None:
            return False
        return all(self.im.master[n].data_ptr() == f['master'][o].data_ptr() and
                   self.im.m[n].data_ptr() == f['m'][o].data_ptr() and
                   self.im.v[n].data_ptr() == f['v'][o].data_ptr()
                   for n, o in zip(f['names'], f['off']))

    def _flatten(self):
        """(重)建展平缓冲区: 当前各张量的值拷进去, 再把 IntMaster 的 dict 指向视图。外部替换过张量 (续跑) 时重做。"""
        im, dev = self.im, self.device
        names = list(self.shapes)
        sizes = [im.master[n].numel() for n in names]
        off = [sum(sizes[:i]) for i in range(len(names))]
        f = {'names': names, 'off': off,
             'master': torch.cat([im.master[n].reshape(-1).to(torch.int32) for n in names]),
             'm': torch.cat([im.m[n].reshape(-1) for n in names]),
             'v': torch.cat([im.v[n].reshape(-1) for n in names]),
             'seg': torch.repeat_interleave(torch.arange(len(names), device=dev),
                                            torch.tensor(sizes, device=dev)),
             'kw0': torch.tensor([self.kw0[n] for n in names], dtype=torch.int64, device=dev),
             'sizes': sizes}
        for n, o, z in zip(names, off, sizes):
            sh = self.shapes[n]
            im.master[n] = f['master'][o:o + z].view(sh)
            im.m[n] = f['m'][o:o + z].view(sh)
            im.v[n] = f['v'][o:o + z].view(sh)
        self._flat = f
        self._lr_vec_key = None

    def _lr_vec(self):
        f = self._flat
        key = tuple(self.lr_q[n] for n in f['names'])
        if self._lr_vec_key != key:
            self._lr_vec_t = torch.repeat_interleave(torch.tensor(key, dtype=torch.int64, device=self.device),
                                                     torch.tensor(f['sizes'], device=self.device))
            self._lr_vec_key = key
        return self._lr_vec_t

    def _wl_fast(self):
        """每张量每步的 2 的幂量化 (int_master.quantize_master), 全部张量一次算: 分段 max -> k -> 舍入。"""
        f = self._flat
        mst = f['master']
        nt = len(f['names'])
        mx = torch.zeros(nt, dtype=torch.int64, device=mst.device).scatter_reduce(
            0, f['seg'], mst.abs().to(torch.int64), reduce='amax', include_self=True)
        kv = _p2k(mx)                                                    # (nt,)
        q = torch.floor(mst.to(F64) * _pow2(-kv)[f['seg']] + 0.5).clamp(-127, 127)
        kwe_v = kv + f['kw0'] - FRAC
        wq, kwe, ks = {}, {}, {}
        for i, (n, o, z) in enumerate(zip(f['names'], f['off'], f['sizes'])):
            sh = self.shapes[n]
            t = q[o:o + z].view(sh)
            if len(sh) == 2:
                t = t.view(sh[0], sh[1], 1, 1)
            wq[n], ks[n], kwe[n] = t, kv[i], kwe_v[i]
        return wq, kwe, ks

    def _adam_flat(self, dW, ks):
        """int_master.IntMaster.adam_step (sr_salt=None, 无 bias correction) 对全部张量一次做完, 逐元素同一公式。"""
        f = self._flat
        kv = torch.stack([ks[n] for n in f['names']])
        gflat = torch.cat([dW[n].reshape(-1) for n in f['names']])
        g = torch.floor(gflat * _pow2(N.GRAD_P - kv)[f['seg']] + 0.5).to(torch.int64).clamp(-N.G_SAFE, N.G_SAFE)
        m, v, mst = f['m'], f['v'], f['master']
        m.copy_(torch.div(IM.B1_Q * m + (1000 - IM.B1_Q) * (g << IM.M_FRAC), 1000, rounding_mode='trunc'))
        v.copy_(v - v // 1000 + ((g * g) << IM.V_FRAC) * (1000 - IM.B2_Q) // 1000)
        sq = IM.isqrt(v) + IM.EPS
        mst -= torch.div(m * self._lr_vec(), sq * (1000 << (IM.M_FRAC - IM.V_FRAC // 2)),
                         rounding_mode='trunc').to(torch.int32)

    # ---- 显式前向 + 反向。值用"槽位"串起来: 每个 tape 项读/写哪些槽位在 _run 里一并记录。
    def _body(self, tin, cin, target, weight):
        """一整步训练, 全部在 GPU 上、没有 host 同步、状态全部原地更新 -> 可以整段录成 CUDA Graph。"""
        wl = self._wl_fast()
        G = _Graph(self)
        lo = G.forward(tin, cin, wl)
        lo_ = lo.detach().requires_grad_(True)
        logp = torch.log_softmax(lo_ * (2.0 ** N.K_LOGIT), dim=1)
        w = weight.to(F64)
        ce = -(logp.gather(1, target.long()[:, None]).squeeze(1) * w).sum() / w.sum()
        ce.backward()
        dW = G.backward(lo_.grad)
        self._adam_flat(dW, wl[2])
        self._step_t.add_(1)
        return ce.detach()

    def _sync_step(self):
        if self._guard_t is None:
            self._guard_t = torch.zeros((), dtype=torch.int64, device=self.device)
        if self._step_t is None:
            self._step_t = torch.zeros((), dtype=torch.int64, device=self.device)
            self._step_seen = None
        if self._step_seen != self.step:                     # 外部改过 step (续跑) -> 重置张量
            self._step_t.fill_(self.step)

    def _graph_key(self, tin, cin, target, weight):
        ptrs = tuple(t.data_ptr() for n in self.shapes for t in (self.im.master[n], self.im.m[n], self.im.v[n]))
        return (tuple(sorted(self.ka.items())), tuple(sorted(self.kadd.items())), self.lr_ref,
                tuple(tin.shape), tuple(cin.shape), tin.dtype, cin.dtype, target.dtype, weight.dtype, ptrs)

    def train_step(self, tin, cin, target, weight):
        if self.adam_bc or self.sr_update:
            raise NotImplementedError('FastModel: adam_bc / sr_update 没有快路径 (部署配置都不用)')
        self._sync_step()
        if not self._flat_ok():
            self._flatten()
        if not self.use_graph:
            ce = self._body(tin, cin, target, weight)
        else:
            key = self._graph_key(tin, cin, target, weight)
            if self._graph is None or self._graph[0] != key:
                # 先 eager 真跑这一步 (同时预热 torch.compile / cuBLAS / 建 OBS 缓冲区), 再录下一步用的图;
                # 录制只记录 kernel 不执行, 状态不动。
                ce = self._body(tin, cin, target, weight)
                self._capture(key, tin, cin, target, weight)
            else:
                _, gr, (st, sc, sg, sw), sce = self._graph
                st.copy_(tin); sc.copy_(cin); sg.copy_(target); sw.copy_(weight)
                gr.replay()
                ce = sce
        self.step += 1
        self._step_seen = self.step
        cef = float(ce)                                     # 每步一次同步 (返回 loss)
        self.loss_bits = cef / math.log(2.0)
        return int(round(cef * 256.0))

    def _capture(self, key, tin, cin, target, weight):
        st, sc, sg, sw = tin.clone(), cin.clone(), target.clone(), weight.clone()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, capture_error_mode=CAPTURE_MODE):
            sce = self._body(st, sc, sg, sw)
        self._graph = (key, gr, (st, sc, sg, sw), sce)
        self.n_capture += 1


class _Graph:
    """一次训练步的显式计算图: forward 记录算子, backward 逆序回放。
    值的身份用 Python id (forward 期间所有中间张量都留在 self._alive 里, id 不会复用)。
    组合算子整体记录 (残差加 / to8 / 卷积+GELU), 前向与反向各是一两个融合核。"""

    def __init__(self, m: FastModel):
        self.m = m
        self.ops = []                  # (kind, out_id, in_ids, payload)
        self._alive = []
        self.single = {}               # 只有一个使用者的卷积输出 id -> (gelu' 表, 下标) 或 None

    def _keep(self, *ts):
        self._alive.extend(ts)

    def _obs(self, name, kbase, mx, lim, nc, numel, dev):
        m = self.m
        if (name, numel) not in m._numel_t:
            m._numel_t[(name, numel)] = torch.tensor(numel, dtype=torch.int64, device=dev)
        m._obs_add(name, kbase, mx.to(torch.int64), lim, nc, numel)

    # ---- 卷积 (+ GELU)
    def conv(self, x, wl, name, k_in, k_out, pad, gelu, dil=1, wo=False, head=False):
        m = self.m
        wq, kwe, _ = wl
        w, b = wq[name + '.w'], wq[name + '.b']
        groups = x.shape[1] if (w.shape[1] == 1 and w.shape[0] == x.shape[1]) else 1
        kb = k_in + kwe[name + '.w']
        sb = kwe[name + '.b'] - kb
        bterm = torch.floor(b.view(1, -1, 1, 1) * _pow2(sb) + 0.5)
        wb = 8 if wo else 0
        shift = ((N.K_LOGIT if head else k_out) - kb) - wb
        bterm_i = bterm.to(torch.int64)
        w32 = w.to(torch.float32)
        gl = None
        dwise = groups > 1
        xp = x                                                      # depthwise: padding 在融合核里做
        if not dwise:                                               # 1x1 / 输入层: fp16 tensor core GEMM
            O, C, kh, kw = w32.shape
            if kh == 1 and kw == 1:
                xp = x.reshape(x.shape[0], C, -1).to(torch.float16)            # (N, C, L)
                oh, ow = x.shape[2], x.shape[3]
            else:                                                   # 输入层: unfold (反向复用)
                xpad = F.pad(x.to(torch.float16), pad)
                oh, ow = xpad.shape[2] - dil * (kh - 1), xpad.shape[3] - dil * (kw - 1)
                xp = F.unfold(xpad, (kh, kw), dilation=dil)                     # (N, C*kh*kw, L)
            acc = _mm_left(w32.reshape(O, -1), xp).view(x.shape[0], O, oh, ow)
        if head:
            y = torch.floor((acc.to(F64) + bterm) * _pow2(-shift) + 0.5)          # logits: float64, 不 clamp
        else:
            lim = 127 << wb
            mode = (2 if wo else 1) if gelu else 0
            tab = _tab('act16' if wo else 'act', int(k_out), x.device) if gelu else None
            if dwise:
                acc = _dw_fwd(xp, w32, dil, pad)
                y, gidx, mx, nc = _epi(acc, bterm_i, shift, lim, mode, tab, True, m._guard_t)
            else:
                y, gidx, mx, nc = _epi(acc, bterm_i, shift, lim, mode, tab, False, m._guard_t)
            self._obs(name, k_out - wb, mx, lim, nc, y.numel(), y.device)
            if gelu:
                gl = (_tab('grad32' if m.grad32 else 'grad', int(k_out), x.device), gidx)
        self.ops.append(('conv', id(y), [id(x)], (name, xp, w32, shift, sb, pad, dil, groups, gl)))
        if name[:4] in ('t_dw', 't_pw', 'v_dw', 'v_pw', 'v_mi'):   # 输出只有一个使用者
            self.single[id(y)] = gl
        self._keep(x, y)
        return y

    def to8(self, x, ke, k):
        if ke == k:
            return x
        y, msk = _to8_fwd(x, _iscal(k - ke, x.device))
        self.ops.append(('to8', id(y), [id(x)], (msk, _scal(2.0 ** -(k - ke), x.device))))
        self._keep(x, y)
        return y

    def add_res(self, x, kx, y, ky, kout, name):
        wb = self.m.wb
        if wb == 0:                                          # nn_int._add_k
            kmax = max(kx, ky)
            sx, sy, spost, kbase, lim = kmax - kx, kmax - ky, kout - kmax, kmax, 127
        else:                                                # nn_int._add_w
            kw = kout - wb
            sx, sy, spost, kbase, lim = kw - kx, kw - ky, 0, kw, 127 << wb
        dv = x.device
        s, msk, mx, nc = _add_fwd(x, y, _iscal(sx, dv), _iscal(sy, dv), _iscal(spost, dv), lim)
        self._obs(name, kbase, mx, lim, nc, s.numel(), s.device)
        self.ops.append(('add', id(s), [id(x), id(y)], (msk, _scal(2.0 ** -(spost + sx), dv),
                                                        _scal(2.0 ** -(spost + sy), dv))))
        self._keep(x, y, s)
        return s

    def forward(self, tin, cin, wl):
        m = self.m
        x = tin.to(torch.float32)
        c = cin.to(torch.float32)
        B, _, Hh, Ww = x.shape
        if c.shape[1] == m.CIN:
            c = torch.cat([c, torch.full((B, 1, Hh, Ww), float(N.INPUT_ONE), dtype=torch.float32,
                                         device=c.device)], 1)
        c = F.pad(c, (0, 0, 1, 0))[:, :, :Hh]
        self._keep(x, c)
        wb, wo = m.wb, m.wo
        w8 = 8 if wo else 0
        ka = m.ka['t_in']
        a = self.conv(x, wl, 't_in', N.INPUT_K, ka, (1, 1, 1, 1), True, wo=wo)
        ae = ka - w8
        for i, d in enumerate((1, 2, 4)):
            kd = m.ka[f't_dw{i}']
            y = self.conv(self.to8(a, ae, ka), wl, f't_dw{i}', ka, kd, (d, d, d, d), False, dil=d)
            kp = m.ka[f't_pw{i}']
            y = self.conv(y, wl, f't_pw{i}', kd, kp, None, True, wo=wo)
            kn = m.kadd[f't_res{i}']
            a = self.add_res(a, ae, y, kp - w8, kn, f't_res{i}')
            ka, ae = kn, kn - wb
        a8 = self.to8(a, ae, ka)
        kv = m.ka['v_in']
        v = self.conv(c, wl, 'v_in', N.INPUT_K, kv, (2, 2, 2, 0), True, wo=wo)
        ve = kv - w8
        for i, d in enumerate((1, 2, 4, 8, 1, 2)):
            km = m.ka[f'v_mix{i}']
            mm = self.conv(a8, wl, f'v_mix{i}', ka, km, None, False, wo=wo)
            ku = m.kadd[f'v_tmix{i}']
            u = self.add_res(v, ve, mm, km - w8, ku, f'v_tmix{i}')
            kd = m.ka[f'v_dw{i}']
            y = self.conv(self.to8(u, ku - wb, ku), wl, f'v_dw{i}', ku, kd, (d, d, d, 0), False, dil=d)
            kp = m.ka[f'v_pw{i}']
            y = self.conv(y, wl, f'v_pw{i}', kd, kp, None, True, wo=wo)
            kn = m.kadd[f'v_res{i}']
            v = self.add_res(v, ve, y, kp - w8, kn, f'v_res{i}')
            kv, ve = kn, kn - wb
        kva = m.kadd['va']
        va = self.to8(self.add_res(a, ae, v, ve, kva, 'va'), kva - wb, kva)
        return self.conv(va, wl, 'out', kva, 0, None, False, head=True)

    def backward(self, g_out):
        m = self.m
        grads = {self.ops[-1][1]: g_out}
        dW = {}
        premax = {}                    # 卷积输出 id -> 生产者核里顺带算好的 max|g * gelu'|

        def acc(i_, gi_):
            grads[i_] = grads[i_] + gi_ if i_ in grads else gi_     # autograd 的到达顺序左折叠

        for kind, oid, ins, p in reversed(self.ops):
            g = grads.pop(oid, None)
            if g is None:
                continue
            if kind == 'conv':
                name, xp, w32, shift, sb, pad, dil, groups, gl = p
                tab, gidx = gl if gl is not None else (None, None)
                mf = premax.pop(oid, None)
                if mf is None:
                    mf = _gmax(g, tab, gidx)
                mant, ex = torch.frexp(mf)
                ex = ex.to(torch.int64)
                kg = torch.where(mant > 0.9921875, ex - 6, ex - 7).clamp(-480, 480)
                kg = torch.where(mf == 0, torch.zeros_like(kg), kg)
                se = (int(m.salt[name + '.w']) * 7919 + m._step_t) & 0xFFFFFF
                base = (_C1 + se * 0x85EBCA6B) & 0xFFFFFFFF
                gq, gsum = _gsr(g, tab, gidx, _pow2(8 - kg), base)        # fp32 整数值 + 整数和
                jac = _pow2(kg - shift)
                jacg = jac.to(torch.float32) if m.grad32 else jac          # 传下去的梯度的 dtype
                kh, kw = w32.shape[2], w32.shape[3]
                if groups > 1:
                    gw = _dw_gw(xp, gq, dil, kh, kw, pad)
                else:                                                     # 1x1 / 输入层 (xp 是 (N,K,L))
                    gw = _gw_seg(xp, gq.reshape(gq.shape[0], gq.shape[1], -1)).view(w32.shape)
                dW[name + '.w'] = gw * jac
                dW[name + '.b'] = gsum * _pow2(kg + sb - shift)
                if name in ('t_in', 'v_in'):
                    continue                                              # 输入不需要梯度
                i0 = ins[0]
                if groups > 1:
                    grads[i0] = _dw_gi(gq, w32, dil, pad, jacg, grads.get(i0))
                else:
                    assert kh == 1 and kw == 1 and pad is None
                    Nn, Oo, Hh, Ww = gq.shape
                    dx = _mm_left(w32[:, :, 0, 0].t(), gq.reshape(Nn, Oo, -1)).reshape(Nn, -1, Hh, Ww)
                    if i0 in self.single and i0 not in grads:
                        grads[i0], premax[i0] = _scale_max(dx, jacg)
                    else:
                        grads[i0] = _scale_acc(dx, jacg, grads.get(i0))
            elif kind == 'to8':
                msk, f = p
                grads[ins[0]] = _mask_scale_acc(g, msk, f, grads.get(ins[0]))
            elif kind == 'add':
                msk, fx, fy = p
                tab_y, gidx_y = self.single.get(ins[1]) or (None, None)
                gx, gy, my = _add_bwd(g, msk, fx, fy, grads.get(ins[0]), grads.get(ins[1]), tab_y, gidx_y)
                grads[ins[0]], grads[ins[1]] = gx, gy
                if ins[1] in self.single:
                    premax[ins[1]] = my
        return dW
