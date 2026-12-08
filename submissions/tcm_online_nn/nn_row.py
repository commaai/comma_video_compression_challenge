"""
[Claude 12-06 CP3] Row-incremental inference on the decoder + integer Q8 probabilities --
bit-identical to the encoder's full-frame forward.

Why row-by-row on the decoder: the vertical branch reads the already decoded rows above (cin shifted
down one row, convolution pads on top only), so row y's probabilities need row y-1 to be decoded first:
384 "GPU computes one row -> CPU decodes one row" round trips per frame.

Split (structure in nn_int.net_spec / nn_fast._Graph.forward):
  * temporal branch a (t_in + 3 blocks) and the 6 v_mix(a) depend only on the previous two frames and
    the cmaps, so they run once per frame at frame start (the same kernels as the encoder).
  * vertical branch per row: v_in (3x5, two rows above) -> 6 blocks [u = v + mix_i; dw (2x3, rows y-d
    and y); pw; GELU; v += .] -> va = to8(a + v) -> head (1x1) -> integer log-softmax -> Q8. The upper
    rows of dw / v_in come from a row cache (read only); this row's new values are returned and written
    back outside the compiled region (Inductor copies whole inputs on in-place writes).
  * one torch.compile for a whole row (Inductor fuses the elementwise chain + dw into a few kernels),
    then captured as one CUDA Graph: the row index is a device scalar, the previous row's tokens are H2D
    from pinned memory, Q8 is D2H to pinned; the host only replays and waits per row. Everything that
    changes per frame (weights, bias terms, shifts, the finishing threshold, the GELU table) lives in
    static buffers copied with copy_ each frame, so the graph is recorded once.

Why bit-identical: every element is computed with the same integer operations as the full-frame version
(integer-valued fp32, partial sums < 2^24, independent of summation order / tiling; the tail is
elementwise), just cut into rows.

OBS (per-layer need / clip count / numel for this frame, which sets the next frame's activation
exponents): the row path does not record it (a per-row reduction would split a row into hundreds of
kernels). Once the frame is decoded everything is known: one full-frame forward with this frame's
weight snapshot (the same kernels as the encoder) records OBS into a shadow object that is merged into
the model after the training step -- bit-identical to the encoder. That forward also yields the
full-frame Q8, compared against the row-wise Q8 (runtime self-check).

Integer Q8 (replacing float log_softmax -> fp16 -> round(x*256)): floating-point exp/log are not
guaranteed bit-identical across GPUs, so the decoder cannot use them.
  logits z are in units of 2^K_LOGIT = 1/128 nat; d_c = max(z) - z_c >= 0 (integer);
  S = sum_j T[d_j],  T[d] = round(2^20 exp(-d/128))            (T = 0 for d >= 1864; S in [2^20, 5*2^20])
  Q8_c = -((d_c * K1 + LG[(S >> 6) - 2^14] + 2^31) >> 32)
         K1 = round(2^32 * 2/ln2),  LG[i] = round(2^32 * 256 * log2((i + 2^14) / 2^14))
  i.e. the fixed-point version of round(256 * log2 p_c) (error < 0.05 Q8 units). The tables are
  generated with decimal on the CPU (correctly rounded, platform independent) and verified with sha256.
"""
from __future__ import annotations

import copy
import hashlib
from decimal import Decimal, getcontext, ROUND_HALF_EVEN

import numpy as np
import torch
import torch.nn.functional as F

try:
    import nn_int as N
    import nn_fast as NF
except ImportError:
    from . import nn_int as N
    from . import nn_fast as NF

F64 = torch.float64
DILS = (1, 2, 4, 8, 1, 2)

# ---------------------------------------------------------------- 整数 Q8
Q8_TABLE_SHA = '52482204938dfe29'          # sha256(T || LG || K1) 的前 16 位
_Q8 = {}


def _q8_host():
    if 'host' in _Q8:
        return _Q8['host']
    getcontext().prec = 50
    l2 = Decimal(2).ln()
    T, d = [], 0
    while True:
        v = int((Decimal(1 << 20) * (Decimal(-d) / 128).exp()).to_integral_value(ROUND_HALF_EVEN))
        T.append(v)
        if v == 0:
            break
        d += 1
    LG = [int((Decimal(1 << 40) * (Decimal(i) / (1 << 14)).ln() / l2).to_integral_value(ROUND_HALF_EVEN))
          for i in range(1 << 14, 5 * (1 << 14) + 1)]
    K1 = int((Decimal(1 << 33) / l2).to_integral_value(ROUND_HALF_EVEN))
    T = np.array(T, np.int64)
    LG = np.array(LG, np.int64)
    h = hashlib.sha256(T.tobytes() + LG.tobytes() + np.int64(K1).tobytes()).hexdigest()
    assert h[:16] == Q8_TABLE_SHA, f'Q8 表 sha {h[:16]} != {Q8_TABLE_SHA}'
    _Q8['host'] = (T, LG, K1)
    return _Q8['host']


def _q8_tables(dev):
    key = str(dev)
    if key not in _Q8:
        T, LG, K1 = _q8_host()
        _Q8[key] = (torch.from_numpy(T).to(dev), torch.from_numpy(LG).to(dev),
                    torch.tensor(K1, dtype=torch.int64, device=dev))
    return _Q8[key]


def _q8_core(lo, T, LG, K1):
    """lo: (5, L) 整数值 float64 logits (单位 1/128 nat) -> (L, 5) int16 Q8 = round(256 log2 p)。全整数。"""
    z = lo.to(torch.int64)
    zmax = z.amax(0, keepdim=True)
    d = zmax - z                                                        # >= 0
    S = T[d.clamp(max=T.numel() - 1)].sum(0, keepdim=True)              # [2^20, 5 * 2^20]
    lg = LG[(S >> 6) - (1 << 14)]
    q = -((d.clamp(max=1 << 30) * K1 + lg + (1 << 31)) >> 32)
    return q.clamp(-32768, 32767).to(torch.int16).t()


_q8_k = NF._k(_q8_core)


def logits_to_q8(lo):
    """(1, 5, H, W) 或 (5, L) 的整数值 logits -> (..., 5) int16 Q8 (整帧: (H, W, 5))。"""
    T, LG, K1 = _q8_tables(lo.device)
    if lo.dim() == 4:
        _, C, Hh, Ww = lo.shape
        return _q8_k(lo[0].reshape(C, -1), T, LG, K1).reshape(Hh, Ww, C)
    return _q8_k(lo, T, LG, K1)


# ---------------------------------------------------------------- 整帧前向 (编码端 / 解码端帧末)
class _GraphNoObs(NF._Graph):
    """帧开始的时间支路: 不记 OBS (OBS 由帧末的整帧前向统一记)。"""

    def _obs(self, *a, **k):
        return None


def side_model(m):
    """FastModel 的影子: 共享权重/激活指数等 (帧内只读), OBS 累加器、guard 独立 ——
    帧末的整帧前向与训练流并发时不写同一块缓冲区。"""
    p = copy.copy(m)
    p._obs_t, p._numel_t, p.obs = {}, {}, {}
    p._guard_t = torch.zeros((), dtype=torch.int64, device=m.device)
    return p


def merge_obs(dst, src):
    """OBS 记录合并 (need 取 max, nclip / numel 求和): 与在同一个累加器里记的结果相同 (与顺序无关)。"""
    for n, o in src.items():
        d = dst.get(n)
        if d is None:
            dst[n] = dict(o)
        else:
            d['need'] = max(d['need'], o['need'])
            d['nclip'] += o['nclip']
            d['numel'] += o['numel']


def full_forward_q8(m, tin, cin, wl):
    """整帧前向 (nn_fast._Graph, 记 OBS 到 m) -> (logits, Q8 (H, W, 5) int16)。编码端每帧一次; 解码端帧末一次。"""
    with torch.no_grad():
        if m._guard_t is None:
            m._guard_t = torch.zeros((), dtype=torch.int64, device=m.device)
        lo = NF._Graph(m).forward(tin, cin, wl)
        return lo, logits_to_q8(lo)


# ---------------------------------------------------------------- 逐行核
def _epi_pack_core(bt, sh, lim: int):
    """nn_fast._epi_prep_core 里与累加值无关的那部分 (每帧每层算一次): 阈值 / 商余 / 2^-sh。
    bad = 1: 超出 fp32 收尾的前提 (|偏置项| >= 2^50 或 |sh| > 40)。"""
    b = bt.view(-1)
    bad = ((b.abs() >= NF._B50).any() | (sh > 40) | (sh < -40)).to(torch.int64)
    s = sh.clamp(-40, 40)
    sp = s.clamp_min(1)
    n = (-s).clamp_min(0)
    one = torch.ones_like(sp)
    c = b + torch.bitwise_left_shift(one, sp - 1)
    cq = c >> sp
    cr = c - torch.bitwise_left_shift(cq, sp)
    pos = s > 0
    thi = torch.where(pos, torch.bitwise_left_shift(one * (lim + 1), sp) - c, (lim >> n) + 1 - b)
    tlo = torch.where(pos, -torch.bitwise_left_shift(one * lim, sp) - c - 1, -(lim >> n) - 1 - b)
    t0 = -cr
    t1 = torch.bitwise_left_shift(one, sp) - cr

    def f32(v, bound):
        return v.clamp(-int(bound), int(bound)).to(torch.float32).view(1, -1, 1, 1)
    mul = ((127 - s).to(torch.int32) << 23).view(torch.float32)
    return (f32(thi, NF._B25), f32(tlo, NF._B25), f32(cq, NF._B24), f32(cr, NF._B24), f32(t0, NF._B25),
            f32(t1, NF._B25), f32(b, NF._B24), mul), bad


def _epi_row_core(acc, pack, sh, lim: int, mode: int, tab, o16: bool):
    """nn_fast._epi32_core 的逐元素部分 (不数裁剪, 不出反向下标)。"""
    thi, tlo, cq, cr, t0, t1, b, mul = pack
    a = acc
    r1 = (a + b) * mul
    r2 = cq + torch.floor((a + cr) * mul)
    r3 = cq - 1.0 + (a >= t0).to(torch.float32) + (a >= t1).to(torch.float32)
    rin = torch.where(sh <= 0, r1, torch.where(sh <= 22, r2, r3))
    yv = torch.where(a >= thi, float(lim), torch.where(a <= tlo, -float(lim), rin))
    return NF._gelu_tail(yv, mode, tab, o16)[0]


def _add_row_core(x, y, sx, sy, spost, lim: int):
    """nn_fast._add_fwd_core 的输出部分 (不记 max / 裁剪数)。"""
    s = NF._ash(x.to(torch.int64), sx) + NF._ash(y.to(torch.int64), sy)
    return NF._ash(s, spost).clamp(-lim, lim).to(torch.float32)


def _to8_row_core(x, sh):
    return NF._ash(x.to(torch.int64), sh).clamp(-127, 127).to(torch.float32)


import os as _os
_MM_SUM = _os.environ.get('NN_ROW_MMSUM', '0') == '1'


def _mm32(wm, X):
    """(O, K) @ (N, K, L), fp32。输入是 |v| <= 127 的整数, K * 127^2 < 2^24 -> 部分和都是精确整数,
    与分块/求和顺序无关 (TF32 必须关, 见 nn_int._f32_guard)。整体编译用 (Triton 不支持 fp16 GEMM 的 out_dtype)。
    [Claude 12-06 opt] NN_ROW_MMSUM=1: 写成广播乘 + 求和, Inductor 融成规约核 (每行少 8 个图节点, 但 5080 上每行 90 -> 117 us, 默认关);
    结果同上 (整数、部分和 < 2^24)。"""
    if _MM_SUM:
        return (wm.to(torch.float32)[None, :, :, None] * X.to(torch.float32)[:, None, :, :]).sum(2)
    return torch.matmul(wm.to(torch.float32), X.to(torch.float32))


def _dw_row_core(rows, d: int, w, Wd: int):
    """depthwise (2 x 3, 膨胀 d) 的一行: rows = (1, C, 2, W+2d) = [第 y-d 行, 第 y 行] (左右各补 d)。
    与 nn_fast._dw_fwd_core 同一组 tap 乘加 (fp32 整数值, 精确)。"""
    acc = None
    for k in range(2):
        for l in range(3):
            t = rows[:, :, k:k + 1, l * d:l * d + Wd] * w[:, 0, k, l].view(1, -1, 1, 1)
            acc = t if acc is None else acc + t
    return acc


def _crow_core(tok, ypos, ar5):
    """上一行 token (W,) uint8 -> cin 的第 y 行 (6, W): one-hot * 64 + 全 1 通道; y == 0 时整行为 0 (下移一行的补零)。"""
    oh = (tok.to(torch.int64).view(1, -1) == ar5.view(-1, 1)).to(torch.float32)
    row = torch.cat([oh, torch.ones_like(oh[:1])], 0) * float(N.INPUT_ONE)
    return row * (ypos > 0).to(torch.float32)


def _vin_unfold_core(win, Wd: int):
    """(6, 3, W+4) 的窗口 -> (90, W), 顺序 = F.unfold (通道, 核行, 核列)。"""
    return torch.stack([win[:, k, l:l + Wd] for k in range(3) for l in range(5)], 1).reshape(-1, Wd)


def _head_core(acc, bterm, sh):
    return torch.floor((acc.to(F64) + bterm) * NF._pow2(-sh) + 0.5)


def _row_core(B, S, wb: int, wo: bool, Wd: int):
    """一行的全部计算 (行号 = B['y'], 设备上的标量)。B = 行缓存 (只读) / 输入, S = 本帧的静态参数。
    返回 (q8 (W, 5) int16, logits (1, 5, 1, W), 新行 [cin 行, u8_0 .. u8_5])。"""
    y = B['y']

    def conv_epi(acc, name, gelu, wo_):
        lim = 127 << (8 if wo_ else 0)
        mode = (2 if wo_ else 1) if gelu else 0
        return _epi_row_core(acc, S[name + '.pk'], S[name + '.sh'], lim, mode, S.get(name + '.tab'), False)

    def add(x, yv, name):
        lim = (127 << wb) if wb else 127
        return _add_row_core(x, yv, S[name + '.sx'], S[name + '.sy'], S[name + '.sp'], lim)

    def t8(x):
        return x if wb == 0 else _to8_row_core(x, S['wb'])

    cr = _crow_core(B['tok'], y, B['ar5'])                              # cin 的第 y 行 (6, W)
    win = torch.cat([B['Cpad'][0].index_select(1, y + B['ar2']), F.pad(cr, (2, 2)).view(6, 1, Wd + 4)], 1)
    X = _vin_unfold_core(win, Wd)
    w = S['v_in.w']
    v = conv_epi(_mm32(w.reshape(w.shape[0], -1), X.view(1, -1, Wd)).view(1, -1, 1, Wd), 'v_in', True, wo)
    new_rows = [cr]
    for i, d in enumerate(DILS):
        u8 = t8(add(v, B['MM'][i].index_select(2, y), f'v_tmix{i}'))
        new_rows.append(u8)
        rows = torch.cat([B['U'][i].index_select(2, y), F.pad(u8, (d, d))], 2)     # 第 y-d 行 (缓存) + 第 y 行
        t = conv_epi(_dw_row_core(rows, d, S[f'v_dw{i}.w'], Wd), f'v_dw{i}', False, False)
        t = conv_epi(_mm32(S[f'v_pw{i}.w'][:, :, 0, 0], t.reshape(1, -1, Wd)).view(1, -1, 1, Wd),
                     f'v_pw{i}', True, wo)
        v = add(v, t, f'v_res{i}')
    va = t8(add(B['A'].index_select(2, y), v, 'va'))
    lo = _head_core(_mm32(S['out.w'][:, :, 0, 0], va.reshape(1, -1, Wd)).view(1, -1, 1, Wd), S['out.bt'], S['out.sh'])
    q8 = _q8_core(lo.view(N.NCLS, Wd), B['T'], B['LG'], B['K1'])
    return q8, lo, new_rows


class RowInfer:
    """一帧的逐行推理器。用法 (解码端):

        ri = RowInfer(model)
        ri.begin_frame(tin_g, wl)          # tin_g: (1, 27, H, W) 设备上; wl = model._wl_fast() 的帧快照
        for y in range(H):
            ri.tok_pin[:] = 第 y-1 行 token  (y = 0 时随意)
            ri.run_row(y)                  # 异步: H2D + 一行 + D2H 到 ri.q8_pin (W, 5) int16
            ri.wait()                      # 等这一行的 Q8
        side = side_model(model); full_forward_q8(side, tin_g, cin_g, wl)   # 帧末: OBS + 自检

    compile=False: 不整体编译 (eager, 调试用; 很慢)。
    """

    def __init__(self, m, H=384, W=512, stream=None, compile=True):
        self.m, self.H, self.W = m, H, W
        dev = self.dev = torch.device(m.device)
        C = m.width
        self.stream = stream if stream is not None else (torch.cuda.current_stream(dev) if dev.type == 'cuda' else None)
        self.use_graph = dev.type == 'cuda'
        pin = dev.type == 'cuda'
        self.tok_pin = torch.zeros(W, dtype=torch.uint8, pin_memory=pin)
        self.y_pin = torch.zeros(1, dtype=torch.int64, pin_memory=pin)
        self.q8_pin = torch.zeros(W, N.NCLS, dtype=torch.int16, pin_memory=pin)
        T, LG, K1 = _q8_tables(dev)
        self.B = {
            'Cpad': torch.zeros(1, 6, H + 2, W + 4, dtype=torch.float32, device=dev),   # cin 行, 上补 2 行, 左右补 2
            'U': [torch.zeros(1, C, H + d, W + 2 * d, dtype=torch.float32, device=dev) for d in DILS],
            'MM': [torch.zeros(1, C, H, W, dtype=torch.float32, device=dev) for _ in DILS],  # v_mix_i(a), 整帧
            'A': torch.zeros(1, C, H, W, dtype=torch.float32, device=dev),                 # a (宽流), 整帧
            'tok': torch.zeros(W, dtype=torch.uint8, device=dev),
            'y': torch.zeros(1, dtype=torch.int64, device=dev),
            'ar5': torch.arange(N.NCLS, device=dev), 'ar2': torch.arange(2, device=dev),
            'T': T, 'LG': LG, 'K1': K1,
        }
        self.S_flat = None                # 本帧静态参数 (首帧建, 之后 copy_)
        self.bad = torch.zeros((), dtype=torch.int64, device=dev)
        N._f32_guard(max(6 * 15, C))                                   # TF32 关着 + K * 127^2 < 2^24
        self._fn = torch.compile(_row_core, dynamic=False) if (compile and dev.type == 'cuda' and N.FAST32) \
            else _row_core
        self._pack = NF._k(_epi_pack_core)
        self._side = None
        self.graph = None
        self.ev = torch.cuda.Event() if dev.type == 'cuda' else None
        self.n_capture = 0

    # ---- 帧开始
    def _frame_params(self, wl):
        """本帧随权重/激活指数变化的全部量 (张量)。与 nn_fast._Graph.conv / add_res 同一套公式。"""
        m = self.m
        wq, kwe, _ = wl
        wb, wo = m.wb, m.wo
        w8 = 8 if wo else 0
        dev = self.dev
        P = {'wb': torch.tensor(wb, dtype=torch.int64, device=dev)}
        bad = []

        def conv(name, k_in, k_out, wo_, gelu, head=False):
            w, b = wq[name + '.w'], wq[name + '.b']
            kb = k_in + kwe[name + '.w']
            sb = kwe[name + '.b'] - kb
            bterm = torch.floor(b.view(1, -1, 1, 1) * NF._pow2(sb) + 0.5)
            sh = (((N.K_LOGIT if head else k_out) - kb) - (8 if wo_ else 0)).to(torch.int64).reshape(())
            P[name + '.w'] = w.to(torch.float32)
            P[name + '.sh'] = sh
            if head:
                P[name + '.bt'] = bterm
            else:
                pk, bd = self._pack(bterm.to(torch.int64), sh, 127 << (8 if wo_ else 0))
                for j, t in enumerate(pk):
                    P[f'{name}.pk{j}'] = t
                bad.append(bd)
            if gelu:
                P[name + '.tab'] = NF._tab('act16' if wo_ else 'act', int(k_out), dev)

        def add(name, kx, ky, kout):
            if wb == 0:
                kmax = max(kx, ky)
                sx, sy, sp = kmax - kx, kmax - ky, kout - kmax
            else:
                kw = kout - wb
                sx, sy, sp = kw - kx, kw - ky, 0
            for k_, v_ in (('.sx', sx), ('.sy', sy), ('.sp', sp)):
                P[name + k_] = torch.tensor(v_, dtype=torch.int64, device=dev)

        kv = m.ka['v_in']
        conv('v_in', N.INPUT_K, kv, wo, True)
        ve = kv - w8
        for i in range(len(DILS)):
            km, ku, kd, kp, kn = (m.ka[f'v_mix{i}'], m.kadd[f'v_tmix{i}'], m.ka[f'v_dw{i}'], m.ka[f'v_pw{i}'],
                                  m.kadd[f'v_res{i}'])
            add(f'v_tmix{i}', ve, km - w8, ku)
            conv(f'v_dw{i}', ku, kd, False, False)
            conv(f'v_pw{i}', kd, kp, wo, True)
            add(f'v_res{i}', ve, kp - w8, kn)
            kv, ve = kn, kn - wb
        add('va', self.ae, ve, m.kadd['va'])
        conv('out', m.kadd['va'], 0, False, False, head=True)
        return P, torch.stack(bad).sum()

    def _S(self):
        """静态参数的视图: pack 拆成 8 个张量存放, 这里按层重新组成 tuple (只是 Python 引用, 不拷贝)。"""
        S = dict(self.S_flat)
        for k in [k for k in S if k.endswith('.pk0')]:
            base = k[:-4]
            S[base + '.pk'] = tuple(S[f'{base}.pk{j}'] for j in range(8))
        return S

    def begin_frame(self, tin, wl, obs_side=None):
        """时间支路 + 6 个 v_mix 整帧算 (与整帧前向同一组核); 竖直支路的帧参数拷进静态缓冲区。行图只在第一次录。
        obs_side: 给了就把这几层的 OBS 记进它 (帧末 vertical_obs_q8 再补竖直支路 -> 合起来 = 整帧前向的 OBS)。"""
        m = self.m
        B = self.B
        with torch.no_grad():
            if obs_side is not None:
                G = NF._Graph(obs_side)
            else:
                if self._side is None:
                    self._side = side_model(m)
                side = self._side
                side.ka, side.kadd = m.ka, m.kadd
                G = _GraphNoObs(side)
            x = tin.to(torch.float32)
            wb, wo = m.wb, m.wo
            w8 = 8 if wo else 0
            ka = m.ka['t_in']
            a = G.conv(x, wl, 't_in', N.INPUT_K, ka, (1, 1, 1, 1), True, wo=wo)
            ae = ka - w8
            for i, d in enumerate((1, 2, 4)):
                kd = m.ka[f't_dw{i}']
                y = G.conv(G.to8(a, ae, ka), wl, f't_dw{i}', ka, kd, (d, d, d, d), False, dil=d)
                kp = m.ka[f't_pw{i}']
                y = G.conv(y, wl, f't_pw{i}', kd, kp, None, True, wo=wo)
                kn = m.kadd[f't_res{i}']
                a = G.add_res(a, ae, y, kp - w8, kn, f't_res{i}')
                ka, ae = kn, kn - wb
            a8 = G.to8(a, ae, ka)
            for i in range(len(DILS)):
                km = m.ka[f'v_mix{i}']
                B['MM'][i].copy_(G.conv(a8, wl, f'v_mix{i}', ka, km, None, False, wo=wo))
            B['A'].copy_(a)
            self.ae = ae
            del G
            P, bad = self._frame_params(wl)
            self.bad.add_(bad)
            if self.S_flat is None:
                self.S_flat = {k: v.clone() for k, v in P.items()}
            else:
                assert self.S_flat.keys() == P.keys()
                for k, v in P.items():
                    self.S_flat[k].copy_(v)
        if self.use_graph and self.graph is None:
            self._capture()

    # ---- 一行
    def _body(self):
        B = self.B
        B['tok'].copy_(self.tok_pin, non_blocking=True)
        B['y'].copy_(self.y_pin, non_blocking=True)
        q8, lo, new_rows = self._fn(B, self._S(), self.m.wb, self.m.wo, self.W)
        self.q8_pin.copy_(q8, non_blocking=True)
        y = B['y']
        Wd = self.W
        B['Cpad'][0, :, :, 2:2 + Wd].index_copy_(1, y + 2, new_rows[0].view(6, 1, Wd))
        for i, d in enumerate(DILS):
            B['U'][i][:, :, :, d:d + Wd].index_copy_(2, y + d, new_rows[i + 1])
        self.lo = lo
        return q8

    def _capture(self):
        """先 eager 跑两遍 (编译/建缓冲区; y = 0 的写入都会被真正的第 0 行覆盖), 再录图。"""
        self.y_pin.zero_()
        s = torch.cuda.Stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                self._body()
        torch.cuda.current_stream(self.dev).wait_stream(s)
        torch.cuda.synchronize(self.dev)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, capture_error_mode=NF.CAPTURE_MODE):
            self._body()
        torch.cuda.synchronize(self.dev)
        self.graph = g
        self.n_capture += 1

    def run_row(self, y):
        self.y_pin[0] = int(y)
        if self.use_graph:
            with torch.cuda.stream(self.stream):
                self.graph.replay()
                self.ev.record(self.stream)
        else:
            with torch.no_grad():
                self._body()

    def wait(self):
        if self.ev is not None:
            self.ev.synchronize()

    def vertical_obs_q8(self, side, cin, wl):
        """帧末: 整帧算竖直支路 + 头 (nn_fast._Graph 的同一组核, OBS 记进 side), 时间支路 / v_mix 用帧开始存下的 A、MM。
        与 begin_frame(obs_side=side) 合起来, 记下的 OBS 与整帧前向 (_Graph.forward) 完全相同。返回整帧 Q8 (H, W, 5)。"""
        m = side
        B = self.B
        with torch.no_grad():
            G = NF._Graph(side)
            c = cin.to(torch.float32)
            Bn, _, Hh, Ww = c.shape
            if c.shape[1] == m.CIN:
                c = torch.cat([c, torch.full((Bn, 1, Hh, Ww), float(N.INPUT_ONE), dtype=torch.float32, device=c.device)], 1)
            c = F.pad(c, (0, 0, 1, 0))[:, :, :Hh]
            wb, wo = m.wb, m.wo
            w8 = 8 if wo else 0
            kv = m.ka['v_in']
            v = G.conv(c, wl, 'v_in', N.INPUT_K, kv, (2, 2, 2, 0), True, wo=wo)
            ve = kv - w8
            for i, d in enumerate(DILS):
                km = m.ka[f'v_mix{i}']
                ku = m.kadd[f'v_tmix{i}']
                u = G.add_res(v, ve, B['MM'][i], km - w8, ku, f'v_tmix{i}')
                kd = m.ka[f'v_dw{i}']
                y = G.conv(G.to8(u, ku - wb, ku), wl, f'v_dw{i}', ku, kd, (d, d, d, 0), False, dil=d)
                kp = m.ka[f'v_pw{i}']
                y = G.conv(y, wl, f'v_pw{i}', kd, kp, None, True, wo=wo)
                kn = m.kadd[f'v_res{i}']
                v = G.add_res(v, ve, y, kp - w8, kn, f'v_res{i}')
                kv, ve = kn, kn - wb
            kva = m.kadd['va']
            va = G.to8(G.add_res(B['A'], self.ae, v, ve, kva, 'va'), kva - wb, kva)
            lo = G.conv(va, wl, 'out', kva, 0, None, False, head=True)
            return logits_to_q8(lo)

    def check_bad(self):
        """帧参数是否超出 fp32 收尾的前提 (一次同步; 帧末调用)。"""
        if int(self.bad) != 0:
            raise RuntimeError('nn_row: 收尾 fp32 快路径的前提被破坏 (|偏置项| >= 2^50 或 |shift| > 40)')
