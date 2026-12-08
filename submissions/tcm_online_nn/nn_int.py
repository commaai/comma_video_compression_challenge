"""
E21: deterministic integer CNN -- framework (taco implements the main body; this file holds the
interfaces, the spec, the reference implementation and TODO stubs).

Design: research/E21_DESIGN.md sections 3-5, research/STRATEGY.md.
Three parts:
  A. fixed-point utilities + int64 reference operators  (usable as the test tool's ground truth)
  B. network spec (layer table) + parameter store + fingerprint
  C. online-training skeleton (replay / strips / rhythm / lag) -- the fast path keeps its TODO

Hard rules (violating any of them breaks cross-machine bit-identity):
  * only integer add/sub/mul, multiply by powers of two, floor; no expf/logf, no non-integer division,
    no floating-point reductions.
  * every partial sum |x| < 2^24 (so fp32 is exact and order-independent); weight gradients use
    wgrad_bmm.
  * int8 quantization scales must be powers of two; stochastic rounding uses a fixed-seed integer PRNG
    (xorshift), never torch.rand.
  * every fast path must produce the same fingerprint on the 5080 and the T4 in two runs
    (tools/t4_check.py covers the operator level).
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field

import torch

try:                                     # [CP1] 主权重/整数 Adam (同目录)
    from int_master import IntMaster, FRAC, B1_Q, B2_Q
except ImportError:                      # 以包方式导入时
    from .int_master import IntMaster, FRAC, B1_Q, B2_Q

NCLS = 5
H, W = 384, 512
WIDTH = 48
CH_TEMPORAL = 27          # t-1, t-2, cmap, cmap2, cmap3 各 5 + y + x
CH_CURRENT = 6            # 当前帧 one-hot 5 + 全 1 (值都是 INPUT_ONE = 64, 见 D 节输入编码)
SEED = 0x51ED270B

# ---------------------------------------------------------------- A. 定点工具


def p2_scale_from_max(max_abs: int) -> int:
    """返回最小 k>=0 使 2^k >= max_abs/127。纯整数; max 与顺序无关(精确)。"""
    v = (int(max_abs) + 126) // 127
    k = 0
    while (1 << k) < v:
        k += 1
    return k


def quantize_int8(x: torch.Tensor, k: int) -> torch.Tensor:
    """整数值张量 -> int8, scale=2^k, round-half-away-from-zero。纯整数运算, 确定性。

    每层的 int8 激活都要经过这种重新量化 (解码路径上也用)。
    激活的 k 必须是【静态】的: 每层一个, 只在帧边界更新 (例如取上一帧训练中见到的 max),
    不能每次前向按当前张量的 max 现算 —— 否则解码端逐行前向和编码端整帧前向的 k 不同, 结果不再逐位相同。
    [Claude 12-05: 原注释"解码路径上不要调用、不重新量化"与 int8 激活的设计矛盾]
    """
    # 这里的 k 是"整数累加值 -> int8"的右移位数 (k >= 0), 和 ParamStore.k (真实值的指数, 可为负) 不是一回事。
    assert k >= 0, "quantize_int8: k 是右移位数, 必须 >= 0"
    xi = x.round().to(torch.int64) if torch.is_floating_point(x) else x.to(torch.int64)
    s = 1 << k
    q = torch.where(xi >= 0, (xi + s // 2) // s, -((-xi + s // 2) // s))
    return q.clamp(-127, 127).to(torch.int8)


def dequantize_int8(q: torch.Tensor, k: int) -> torch.Tensor:
    """真实值 = q * 2^k。k 可以为负 (权重 |w| < 1 时一定为负)。2.0**k 在 |k| < 126 时是精确的 2 的幂。
    [Claude 12-05: 原版 1 << k 不能表示负 k]"""
    return q.to(torch.float32) * (2.0 ** k)


def wgrad_bmm(x: torch.Tensor, g: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """确定性权重梯度: dW = x^T @ g, 沿【求和维 N】每 `chunk` 行分段 fp32, 段间 fp64 相加。

    x: (N, K), g: (N, M), 元素是 |v| <= 127 的整数; 返回 (K, M) 的 fp64 精确结果。
    每段部分和 <= 1024*127*127 < 2^24 -> fp32 精确; 段间和 < 2^53 -> fp64 精确, 与顺序无关。
    依据 tools/t4_check.py 的 wgrad_bmm。cuDNN 的卷积反向不可用 (T4 上误差 0.0286)。
    [Claude 12-05 修正: 原版按 K 维分段, 求和维 N=196,608 仍在一次 fp32 归约里, 实测误差 322]
    """
    assert x.shape[0] == g.shape[0]
    N, K = x.shape
    M = g.shape[1]
    pad = (-N) % chunk                                    # 补零行: 对和没有影响
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        g = torch.nn.functional.pad(g, (0, 0, 0, pad))
    xs = x.to(torch.float32).reshape(-1, chunk, K)        # (B, c, K) 整数值
    gs = g.to(torch.float32).reshape(-1, chunk, M)        # (B, c, M)
    return torch.bmm(xs.transpose(1, 2), gs).to(torch.float64).sum(0)


def conv2d_ref_int64(x: torch.Tensor, w: torch.Tensor, bias=None, stride=1, pad=0, dilation=1,
                     groups=1) -> torch.Tensor:
    """int64 精确卷积, 只用于单元测试(慢)。x,w: int64 (N,C,H,W)/(O,C/g,kh,kw)。"""
    x = x.to(torch.int64)
    w = w.to(torch.int64)
    if pad:
        x = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    N, C, Hh, Ww = x.shape
    O, Cg, kh, kw = w.shape
    assert Cg * groups == C
    oh = (Hh - dilation * (kh - 1) - 1) // stride + 1
    ow = (Ww - dilation * (kw - 1) - 1) // stride + 1
    out = torch.zeros(N, O, oh, ow, dtype=torch.int64)
    for oy in range(oh):
        for ox in range(ow):
            patch = x[:, :, oy * stride:oy * stride + dilation * (kh - 1) + 1:dilation,
                      ox * stride:ox * stride + dilation * (kw - 1) + 1:dilation]   # (N,C,kh,kw)
            for og in range(groups):
                xs = patch[:, og * Cg:(og + 1) * Cg].reshape(N, Cg * kh * kw)
                ws = w[og * (O // groups):(og + 1) * (O // groups)].reshape(O // groups, Cg * kh * kw)
                out[:, og * (O // groups):(og + 1) * (O // groups), oy, ox] = xs @ ws.T
    if bias is not None:
        out += bias.to(torch.int64).view(1, -1, 1, 1)
    return out


# ---------------------------------------------------------------- B. 网络规格

@dataclass
class Layer:
    kind: str                 # conv | dwconv | linear | gelu | add | head
    name: str
    cout: int = 0
    cin: int = 0
    k: tuple = (1, 1)
    dil: int = 1
    causal_v: bool = False    # 竖直因果(只在 y 方向上方补零)
    residual: bool = False


def net_spec(width: int = WIDTH) -> list[Layer]:
    """按 E21_DESIGN §3, 与研究版 scripts/e21d_focus.py 的 Net 逐层对应 (55,061 参数):

        a = gelu(t_in(tin));            for 3 块: a = a + gelu(pw(dw(a)))
        v = gelu(v_in(shift(cin)));     for 6 块: v = v + gelu(pw(dw(v + mix(a))))
        logits = out(v + a)

    [Claude 12-05 修正: 补上 6 个 mix 1x1 (加在块的输入上, 不是 pw 之后)、t_in/v_in 后的 GELU、
     输出头参数 (输入是 v + a 的 48 通道, 不是拼接的 96 通道)。原版 40,704 参数。]
    [CP1: 加 width 参数, 默认 WIDTH=48 (与部署一致)。]
    """
    W = width
    L = [Layer('conv', 't_in', cin=CH_TEMPORAL, cout=W, k=(3, 3)), Layer('gelu', 't_in_act')]
    for i, d in enumerate((1, 2, 4)):
        L += [Layer('dwconv', f't_dw{i}', cin=W, cout=W, k=(3, 3), dil=d),
              Layer('linear', f't_pw{i}', cin=W, cout=W),
              Layer('gelu', f't_act{i}'), Layer('add', f't_res{i}', residual=True)]
    L += [Layer('conv', 'v_in', cin=CH_CURRENT, cout=W, k=(3, 5), causal_v=True), Layer('gelu', 'v_in_act')]
    for i, d in enumerate((1, 2, 4, 8, 1, 2)):
        L += [Layer('linear', f'v_mix{i}', cin=W, cout=W),          # 1x1(时间支路特征 a)
              Layer('add', f'v_tmix{i}'),                                   # u = v + mix(a)  (块的输入)
              Layer('dwconv', f'v_dw{i}', cin=W, cout=W, k=(2, 3), dil=d, causal_v=True),
              Layer('linear', f'v_pw{i}', cin=W, cout=W),
              Layer('gelu', f'v_act{i}'), Layer('add', f'v_res{i}', residual=True)]
    L += [Layer('add', 'va'),                                               # v + a
          Layer('head', 'out', cin=W, cout=NCLS)]
    return L


def param_shapes(spec: list[Layer]) -> dict[str, tuple]:
    sh = {}
    for l in spec:
        if l.kind in ('conv', 'dwconv'):
            g = l.cin if l.kind == 'dwconv' else 1
            sh[l.name + '.w'] = (l.cout, l.cin // g, *l.k)
            sh[l.name + '.b'] = (l.cout,)
        elif l.kind in ('linear', 'head'):
            sh[l.name + '.w'] = (l.cout, l.cin)
            sh[l.name + '.b'] = (l.cout,)
    return sh


@dataclass
class ParamStore:
    """int8 权重 + 每张量 2 的幂 scale(存 k) + 整数 Adam 状态。"""
    q: dict = field(default_factory=dict)      # name -> int8 tensor
    k: dict = field(default_factory=dict)      # name -> int (scale = 2**k)
    m: dict = field(default_factory=dict)      # Adam 一阶矩(int64)
    v: dict = field(default_factory=dict)      # Adam 二阶矩(int64)

    def fingerprint(self) -> str:
        """覆盖全部状态: 权重、scale、Adam 的 m/v (失步常常先出现在优化器状态里)。
        [Claude 12-05: 原版只哈希权重] PRNG 状态由调用方另外记进日志。"""
        h = hashlib.sha256()
        for name in sorted(self.q):
            h.update(name.encode())
            h.update(struct.pack('<i', self.k[name]))
            h.update(self.q[name].contiguous().cpu().numpy().tobytes())
            for st in (self.m, self.v):
                if name in st:
                    h.update(st[name].contiguous().cpu().numpy().tobytes())
        return h.hexdigest()

    def init_from_seed(self, spec: list[Layer], seed: int = SEED) -> None:
        """确定性初始化: 整数 PRNG -> 均匀 int8 (跨机器一致, 不用 torch.rand)。"""
        g = torch.Generator(device='cpu').manual_seed(seed)   # TODO(taco): 换 xorshift, 不依赖 torch RNG
        # [Claude 12-05 修正] 原版: 偏置 shape 只有一维 -> IndexError; 幅度 sqrt(2/fan_in) 与研究版不同; k=10 占位。
        # 研究版 = PyTorch Conv2d 默认初始化: 权重和偏置都是 U(-b, b), b = 1/sqrt(fan_in),
        #   fan_in = (cin/groups)*kh*kw (偏置用所属权重的 fan_in)。
        # 这里: 取最大的 k 使 127*2^k >= b (真实值 = q*2^k, k < 0), q 均匀取自 [-lim, lim], lim = floor(b/2^k)。
        # 只用正确舍入的 IEEE 运算 (sqrt、除法、2 的幂比较), 不用 log2, 跨机器一致。
        shapes = param_shapes(spec)
        for name, shape in shapes.items():
            wshape = shape if name.endswith('.w') else shapes[name[:-2] + '.w']
            fan_in = math.prod(wshape[1:])
            b = 1.0 / math.sqrt(fan_in)
            k = 0
            while 127.0 * 2.0 ** (k - 1) >= b:
                k -= 1
            lim = min(127, int(b / 2.0 ** k))
            q = torch.randint(-lim, lim + 1, shape, generator=g, dtype=torch.int16).to(torch.int8)
            self.q[name] = q
            self.k[name] = k


# ---------------------------------------------------------------- C. 在线训练骨架

STEP_SCHEDULE = ((100, 20), (300, 10), (10 ** 9, 6))     # 部署节奏 20/10/6
LAG = 2                   # 第 t 帧用"数据截至 t-2 帧"训练出的权重预测
WINDOW = 16               # 训练帧从 [hi-15, hi] 均匀抽, hi = t-1 (解第 t 帧的同时训练)
BAND, CTX = 96, 32        # 条带 96 行, 上方 32 行只做感受野预热, 不计损失
UNIFORM_FRAC = 0.25       # 条带位置: 25% 均匀, 75% 按该帧每行 TCM 码长加权
BATCH = 4
LR_Q = 1049               # Adam lr 1e-3 的定点表示 (lr_q / 1<<20 = 1.0004e-3; 研究版 lr=1e-3, beta1/beta2=0.9/0.999, eps=1e-8) [Claude 12-05: 原 1000 = 9.54e-4]
ADAM_B1_Q, ADAM_B2_Q = 900, 999


def steps_for_frame(t: int) -> int:
    for upto, s in STEP_SCHEDULE:
        if t < upto:
            return s


def strip_sample(rng_state: int, t: int, loss_rows: int = 64, ctx_rows: int = 32, budget: int = 4):
    """条带采样: 96 行全宽, 只对下方 64 行计损失; 中心按 TCM 码长分布抽样, 25% 均匀。

    TODO(taco): 用解码端记录的每行码长做加权抽样; 随机数必须来自固定种子整数 PRNG,
    并把 rng_state 在 encoder/decoder 两侧以完全相同顺序推进。
    研究版 (scripts/e21d_focus.py) 的完整协议, 供对照:
      帧   fr ~ 均匀 [max(0, hi-WINDOW+1), hi], hi = t-1
      行   r  ~ 75%: 按该帧每行码长 ROWC[fr] (+1e-3) 加权; 25%: 均匀 [0, H)
      条带 y0 = clamp(r - CTX - (BAND-CTX)//2, 0, H-BAND); 损失只算 [y0+CTX, y0+BAND)
      权重 w  = 该像素码长(bit) + 0.5
    """
    rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    rows = []
    for i in range(budget):
        rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        # TODO: 25% 均匀 / 75% 按码长; 这里是均匀占位
        rows.append((ctx_rows + (rng_state >> 33) % H) % H)
    return rows, rng_state


class IntAdam:
    """整数 Adam 骨架: 只用整数加/乘/移位; 除法用"乘倒数+移位"查表(定点)。

    TODO(taco): sqrt 用整数 Newton 迭代; 1/sqrt 用查表; 更新用随机舍入到 int8。
    """

    def __init__(self, store: ParamStore):
        self.store = store

    def step(self, grads: dict[str, torch.Tensor], step: int) -> None:
        raise NotImplementedError("TODO(taco): 整数 Adam + 随机舍入")


def train_step(store: ParamStore, batch: dict, step: int):
    """一步训练。batch 包含: 条带输入(时间支路/当前帧支路 int8)、目标类别、
    以及该像素的 TCM 码长(bit, int16, 用来加权损失: w = bits + 0.5 -> 定点)。"""
    raise NotImplementedError("TODO(taco): 前向 -> 交叉熵(定点) -> 反向 -> wgrad_bmm -> IntAdam")


def forward_rows(store: ParamStore, frame_ctx: dict, upto_row: int) -> torch.Tensor:
    """第 [0, upto_row) 行的 logits, (upto_row, 512, 5)。

    竖直支路必须"逐行增量": 每层只算新的一行并缓存上方各行特征; 纯 Python 逐层调用太慢,
    部署时用 CUDA Graph 回放(每帧 384 次) 或 C++ 扩展。这里给形状契约, 具体实现 TODO(taco)。

    输入 frame_ctx:
      t1, t2, cmap, cmap2, cmap3: (H, W) uint8 类别图(one-hot 由本函数内部做, 省显存)
      (y 坐标隐含在行号里, x 用 arange)
    """
    raise NotImplementedError("TODO(taco): 竖直因果逐行增量前向")


def logits_to_q8_probs(logits_q: torch.Tensor) -> torch.Tensor:
    """logits(定点) -> log2 概率 int16 Q8, 形状 (H, 512, 5), 与 TCM 的 `TCM_NN` 文件格式一致。

    必须用整数查表(squash/softmax 近似), 不许 expf/logf。
    TODO(taco): 用 TCM 现有的 stretch/squash 表 + 整数 log2。
    """
    raise NotImplementedError("TODO(taco)")


# ---------------------------------------------------------------- D. 一致性测试用的整数算子
# 说明: 这些是 tools/nn_int_check.py 的接口实现。为了"精确"和"跨设备一致", 归约全部在 float64
# 上进行: 所有中间值都是整数值且 < 2^53, float64 的加减精确且与求和顺序无关, 因此 CPU 与 GPU
# 逐位一致。int8/int32 + torch._int_mm 的快路径是后续优化, 正确性以本参考实现为准。
# 输入编码 [Claude 12-05 按评审第 24 条改; 原版坐标 scale 1/127, 不是 2 的幂, 且和 one-hot 通道不共用系数]:
#   tin / cin 的所有通道共用指数 INPUT_K = -6 (真实值 = q * 2^-6):
#   one-hot 的 1 和 cin 的"全 1"通道 = INPUT_ONE = 64; 0 = 0 (含 cmap 越界和早期帧门控的整张置零);
#   y/x 坐标 c in [-1, 1] (研究版 linspace) -> round(64 * c) in [-64, 64], 误差 <= 1/128。
#   这样第一层之后每层的激活系数都是 2 的幂, act(x, k) 的表才对得上。
INPUT_K = -6
INPUT_ONE = 1 << -INPUT_K       # 64


def coord_q(i: int, n: int) -> int:
    """第 i 个坐标 (0..n-1), c = 2i/(n-1) - 1 -> round(64 c), 0.5 向上舍入。纯整数。0 -> -64, n-1 -> +64。"""
    d = n - 1
    return (2 * (128 * i - 64 * d) + d) // (2 * d)


def _f64(t):
    return t.to(torch.float64)


def conv2d(x, w, dilation=1, groups=1, dev=None):
    """无 padding 的精确整数卷积。x (N,C,H,W), w (O,C/g,kh,kw)。

    快速路径逐 (k,l) 做一次广播乘 (depthwise) 或一次 GEMM (dense), 与逐元素定义逐位相同:
    所有乘积和部分和都是 < 2^53 的整数, float64 的加法是精确的 -> 与求和顺序/设备无关。
    [CP1] 原版逐 (k,l) 再逐 group 的 einsum 在 depthwise 48 组时要 432 次小 einsum, 太慢。
    """
    x, w = _f64(x), _f64(w)
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    assert Cg * groups == C, (Cg, groups, C)
    oh = H - dilation * (kh - 1)
    ow = W - dilation * (kw - 1)
    if groups == C and O == C and Cg == 1:                        # depthwise
        out = None
        for k in range(kh):
            for l in range(kw):
                t = x[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow] \
                    * w[:, 0, k, l].view(1, C, 1, 1)
                out = t if out is None else out + t
        return out
    if groups == 1:                                               # dense: 每个 (k,l) 一次 GEMM
        out = torch.zeros(N, O, oh, ow, dtype=torch.float64, device=x.device)
        for k in range(kh):
            for l in range(kw):
                patch = x[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow].reshape(N, C, -1)
                out += torch.matmul(w[:, :, k, l], patch).reshape(N, O, oh, ow)
        return out
    Og = O // groups                                              # 通用 groups
    out = torch.zeros(N, O, oh, ow, dtype=torch.float64, device=x.device)
    for k in range(kh):
        ys = k * dilation
        for l in range(kw):
            xs = l * dilation
            patch = x[:, :, ys:ys + oh, xs:xs + ow]              # (N,C,oh,ow) view
            for gi in range(groups):
                xg = patch[:, gi * Cg:(gi + 1) * Cg].reshape(N, Cg, -1)
                wg = w[gi * Og:(gi + 1) * Og, :, k, l]           # (Og,Cg)
                out[:, gi * Og:(gi + 1) * Og] += torch.einsum('ncl,oc->nol', xg, wg).reshape(N, Og, oh, ow)
    return out


def conv2d_grad_input(g, w, x_shape, dilation=1, groups=1, dev=None):
    """dL/dx (无 padding), 逐 (k,l) scatter-add 精确整数结果。

    [CP1] 不用 conv_transpose2d: cuDNN 的反向卷积在 fp64 下也可能走 Winograd/FFT, 不保证整数精确;
    这里只做 (k,l) 次的 GEMM/广播加, 部分和 < 2^53 -> 精确且与设备无关。
    """
    N, C, H, W = x_shape
    g, w = _f64(g), _f64(w)
    O, Cg, kh, kw = w.shape
    assert O == g.shape[1] and Cg * groups == C
    oh, ow = g.shape[2], g.shape[3]
    dx = torch.zeros(N, C, H, W, dtype=torch.float64, device=g.device)
    if groups == C and O == C and Cg == 1:                        # depthwise
        for k in range(kh):
            for l in range(kw):
                dx[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow] += \
                    g * w[:, 0, k, l].view(1, C, 1, 1)
        return dx
    G = g.reshape(N, O, -1)
    if groups == 1:
        for k in range(kh):
            for l in range(kw):
                dxp = torch.matmul(w[:, :, k, l].t(), G)         # (C,O)@(N,O,L) -> (N,C,L)
                dx[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow] += dxp.reshape(N, C, oh, ow)
        return dx
    Og = O // groups
    for k in range(kh):
        for l in range(kw):
            patch = dx[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow]
            for gi in range(groups):
                xg = torch.einsum('nol,oc->ncl', G[:, gi * Og:(gi + 1) * Og], w[gi * Og:(gi + 1) * Og, :, k, l])
                patch[:, gi * Cg:(gi + 1) * Cg] += xg.reshape(N, Cg, oh, ow)
    return dx


def conv2d_grad_weight(x, g, w_shape, dilation=1, groups=1, dev=None):
    """dL/dw (无 padding), 逐 (k,l) 精确内积, 不展开大张量 (最坏 |sum| ~3.2e9 < 2^53)。"""
    x, g = _f64(x), _f64(g)
    N, C, H, W = x.shape
    O, Cg, kh, kw = w_shape
    assert Cg * groups == C and O == g.shape[1]
    oh, ow = g.shape[2], g.shape[3]
    Og = O // groups
    dw = torch.zeros(O, Cg, kh, kw, dtype=torch.float64, device=x.device)
    G = g.reshape(N, O, -1)
    if groups == C and O == C and Cg == 1:                        # depthwise: 一次归约
        for k in range(kh):
            for l in range(kw):
                dw[:, 0, k, l] = (x[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow]
                                  * g).sum(dim=(0, 2, 3))
        return dw
    for k in range(kh):
        for l in range(kw):
            patch = x[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow]
            for gi in range(groups):
                xg = patch[:, gi * Cg:(gi + 1) * Cg].reshape(N, Cg, -1)
                gg = G[:, gi * Og:(gi + 1) * Og]                  # (N,Og,L)
                dw[gi * Og:(gi + 1) * Og, :, k, l] = torch.einsum('ncl,nol->oc', xg, gg)
    return dw


# ---------------------------------------------------------------- D2. CP2 快路径 (fp32 精确)
# [Claude 12-06 CP2] 上面三个参考算子的 fp32 版本, 只给 Model 内部用 (参数都是 |v| <= 127 的整数值:
# 卷积输入经 _to8/_requant8, 权重是 int8, 反向的 g 是 _grad_q 量化后的 int8 尾数)。
# 精确性论证: 每个乘积 <= 127*127 = 16129; 卷积/对输入求导的每个输出最多 C*kh*kw <= 48*9 项
# (<= 7.0e6 < 2^24), 对权重求导沿 N*L 每 _SEG = 1024 项一段 (<= 1.65e7 < 2^24), 段内 fp32 部分和
# 无论什么顺序都是精确整数, 段间转 float64 再加 (< 2^53)。所以结果与 float64 参考逐位相同,
# 与求和顺序 / GPU 型号无关。前提: fp32 matmul 不走 TF32 (下面断言) —— T4 本来就没有 TF32。
# 5080 实测 (B=4, 96x512, wide=8 wide_out): 权重梯度 1338 ms -> 见 REVIEW CP2 段。
import os as _os
FAST32 = _os.environ.get('NN_INT_FAST', '1') != '0'
_SEG = 1024


def _f32_guard(dense_terms):
    assert dense_terms * 127 * 127 < (1 << 24), dense_terms
    assert not torch.backends.cuda.matmul.allow_tf32, 'TF32 会破坏 fp32 精确性'


def _conv2d_f32(x, w, dilation=1, groups=1):
    """conv2d 的 fp32 精确版 (见 D2 段说明), 返回 float64。"""
    N_, C, H_, W_ = x.shape
    O, Cg, kh, kw = w.shape
    if groups not in (1, C) or (groups == C and not (O == C and Cg == 1)):
        return conv2d(x, w, dilation=dilation, groups=groups)
    _f32_guard(Cg * kh * kw)
    x, w = x.to(torch.float32), w.to(torch.float32)
    oh, ow = H_ - dilation * (kh - 1), W_ - dilation * (kw - 1)
    out = None
    for k in range(kh):
        for l in range(kw):
            p = x[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow]
            if groups == C:
                t = p * w[:, 0, k, l].view(1, C, 1, 1)
            else:
                t = torch.matmul(w[:, :, k, l], p.reshape(N_, C, -1)).reshape(N_, O, oh, ow)
            out = t if out is None else out + t
    return out.to(torch.float64)


def _conv2d_grad_input_f32(g, w, x_shape, dilation=1, groups=1):
    """conv2d_grad_input 的 fp32 精确版, g 是整数值 (|g| <= 127), 返回 float64。"""
    N_, C, H_, W_ = x_shape
    O, Cg, kh, kw = w.shape
    if groups not in (1, C) or (groups == C and not (O == C and Cg == 1)):
        return conv2d_grad_input(g, w, x_shape, dilation=dilation, groups=groups)
    _f32_guard((1 if groups == C else O) * kh * kw)
    g, w = g.to(torch.float32), w.to(torch.float32)
    oh, ow = g.shape[2], g.shape[3]
    dx = torch.zeros(N_, C, H_, W_, dtype=torch.float32, device=g.device)
    G = g.reshape(N_, O, -1)
    for k in range(kh):
        for l in range(kw):
            sl = dx[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow]
            if groups == C:
                sl += g * w[:, 0, k, l].view(1, C, 1, 1)
            else:
                sl += torch.matmul(w[:, :, k, l].t(), G).reshape(N_, C, oh, ow)
    return dx.to(torch.float64)


def _conv2d_grad_weight_f32(x, g, w_shape, dilation=1, groups=1):
    """conv2d_grad_weight 的 fp32 精确版: 沿 N*L 每 _SEG 项一段 fp32, 段间 float64。返回 float64。"""
    N_, C, H_, W_ = x.shape
    O, Cg, kh, kw = w_shape
    if groups not in (1, C) or (groups == C and not (O == C and Cg == 1)):
        return conv2d_grad_weight(x, g, w_shape, dilation=dilation, groups=groups)
    _f32_guard(_SEG)
    x, g = x.to(torch.float32), g.to(torch.float32)
    oh, ow = g.shape[2], g.shape[3]
    L = oh * ow
    pad = (-L) % _SEG
    S = (L + pad) // _SEG
    G = g.reshape(N_, O, L)
    if pad:
        G = torch.nn.functional.pad(G, (0, pad))
    G = G.view(N_, O, S, _SEG).transpose(1, 2)                      # (N,S,O,SEG)
    dw = torch.zeros(O, Cg, kh, kw, dtype=torch.float64, device=x.device)
    for k in range(kh):
        for l in range(kw):
            p = x[:, :, k * dilation:k * dilation + oh, l * dilation:l * dilation + ow].reshape(N_, C, L)
            if pad:
                p = torch.nn.functional.pad(p, (0, pad))
            p = p.view(N_, C, S, _SEG).transpose(1, 2)              # (N,S,C,SEG)
            if groups == C:
                part = (p * G).sum(-1)                              # (N,S,C): 每段 <= SEG 项, 精确
                dw[:, 0, k, l] = part.to(torch.float64).sum(dim=(0, 1))
            else:
                part = torch.matmul(G, p.transpose(-1, -2))         # (N,S,O,C)
                dw[:, :, k, l] = part.to(torch.float64).sum(dim=(0, 1))
    return dw


def requant(acc, shift, dev=None):
    """round-to-nearest(acc / 2^shift), clamp int8。"""
    near = torch.div(acc.to(torch.int64) + (1 << (shift - 1)), 1 << shift, rounding_mode='floor')
    return near.clamp(-127, 127).to(torch.int8)       # [Claude 12-05 评审第 25 条] 对称 ±127, 与 quantize_int8 一致


def _mix32(x):
    """murmur3 fmix32, 纯 32 位整数 (torch int64 内非负, 右移是逻辑右移)。"""
    z = (x + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (z ^ (z >> 16)) & 0xFFFFFFFF


def stoch_round(acc, shift, seed, salt, dev=None):
    """无偏随机舍入: floor 或 floor+1, 概率 = 余数/2^shift。
    随机数由 (seed, salt, 元素下标) 的 counter-based 哈希给出, 与设备/批次/调用顺序无关。"""
    acc = acc.to(torch.int64)
    fl = torch.div(acc, 1 << shift, rounding_mode='floor')
    frac = acc - (fl << shift)                       # [0, 2^shift)
    idx = torch.arange(acc.numel(), dtype=torch.int64, device=acc.device)
    base = (int(seed) * 0x9E3779B9 + int(salt) * 0x85EBCA6B) & 0xFFFFFFFF   # [Claude 12-05] 先在 Python 里截到 32 位, 否则大 seed/salt 超出 int64 -> OverflowError
    key = (idx + base) & 0xFFFFFFFF
    thr = _mix32(key) & ((1 << shift) - 1)
    up = (frac > thr).to(torch.int64)
    return (fl + up).clamp(-127, 127).to(torch.int8)  # [Claude 12-05 评审第 25 条] 对称 ±127


# [Claude 12-05 按评审第 23 条改] 原版只有一张表, 输入固定按 1/127 解释, 只覆盖 GELU 在 [-1, 1] 上的一段。
# 现在每个指数 k 一张表: 真实值 x = q * 2^k, T_k[q] = round(gelu(q * 2^k) / 2^k), 输出沿用同一个 k
# (|gelu(x)| <= |x|, 不会溢出, 也不用再 requant)。表由 scripts/gen_act_tables.py 用 mpmath 60 位精度生成后
# 冻结在这里 (离最近的 .5 舍入边界 >= 9e-4, 与生成精度无关), 所以各机器逐位相同, 不依赖 libm 的 erf。
# 每行 256 字节 (q = -128..127) 的 int8 补码, 十六进制。
ACT_K_RANGE = range(-8, 9)
_ACT_HEX = {
    -8: "d9d9d9d9d9d9d9d9dadadadadadadbdbdbdbdbdbdcdcdcdcdcdddddddddddedededededfdfdfdfe0e0e0e0e1e1e1e1e2e2e2e2e3e3e3e3e4e4e4e5e5e5e5e6e6e6e7e7e7e8e8e8e9e9e9eaeaeaebebebecececedededeeeeeeefeff0f0f0f1f1f2f2f2f3f3f4f4f4f5f5f6f6f7f7f8f8f8f9f9fafafbfbfcfcfdfdfefeffff000001010202030304040505060607070808090a0a0b0b0c0c0d0d0e0f0f101011121213131415151616171818191a1a1b1c1c1d1e1e1f2020212222232424252626272828292a2b2b2c2d2d2e2f30303132333334353636373839393a3b3c3c3d3e3f404041424344444546474848494a4b4c4d4d4e4f50515252535455565758",
    -7: "ecececebebebebebebebebebebebebebebebebebeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaeaebebebebebebebebebebebebebebececececececececedededededededeeeeeeeeeeefefefefeff0f0f0f0f1f1f1f1f2f2f2f3f3f3f3f4f4f4f5f5f5f6f6f7f7f7f8f8f8f9f9fafafafbfbfcfcfdfdfefeffff000001010202030304040505060607080809090a0b0b0c0d0d0e0e0f10101112121314151516171718191a1a1b1c1d1d1e1f2021212223242525262728292a2b2b2c2d2e2f30313232333435363738393a3b3c3d3e3f3f404142434445464748494a4b4c4d4e4f5051525354555658595a5b5c5d5e5f6061626364656667686a6b",
    -6: "fdfdfdfdfdfdfdfcfcfcfcfcfcfcfcfcfcfbfbfbfbfbfbfbfbfafafafafafafafaf9f9f9f9f9f9f9f9f8f8f8f8f8f8f8f8f7f7f7f7f7f7f7f7f7f6f6f6f6f6f6f6f6f6f6f6f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f6f6f6f6f6f6f6f6f7f7f7f7f7f8f8f8f8f8f9f9f9fafafafbfbfbfcfcfcfdfdfefeffff00000101020203030404050606070808090a0a0b0c0c0d0e0f1010111213141415161718191a1b1b1c1d1e1f202122232425262728292a2b2c2d2e2f3032333435363738393a3b3c3e3f4041424344454648494a4b4c4d4e4f51525354555657585a5b5c5d5e5f6061636465666768696a6c6d6e6f7071727374757778797a7b7c",
    -5: "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fffffffffffffffffffffffffffffffffefefefefefefefefefefdfdfdfdfdfdfdfdfcfcfcfcfcfcfcfcfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfcfcfcfcfcfdfdfdfefeffff000001010202030304050506070809090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f2022232425262728292b2c2d2e2f3031323435363738393a3b3c3d3f404142434445464748494a4b4c4d4e505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    -4: "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fffffffffffffffffffffffefefefefefefefefdfdfdfdfdfdfdfdfefefefefeffff00000101020203040506060708090a0b0c0d0f1011121314151618191a1b1c1d1e1f2021222425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    -3: "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ffffffffffffffffffffffffff0000010102030405060708090a0b0c0d0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    -2: "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ffffffff00000101020304060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    -1: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    0: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    1: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    2: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    3: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    4: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    5: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    6: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    7: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    8: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
}
_ACT_SHA256 = "114a9dcdff989208b530d80d3101158949458a7607e83d1fb0f3b08caf021399"
_ACT_TABLES: dict = {}


def _act_table(k: int) -> torch.Tensor:
    if not _ACT_TABLES:
        import hashlib as _h
        assert _h.sha256(''.join(_ACT_HEX[j] for j in sorted(_ACT_HEX)).encode()).hexdigest() == _ACT_SHA256, \
            "GELU 表被改动过"
        for j, hx in _ACT_HEX.items():
            _ACT_TABLES[j] = torch.frombuffer(bytearray.fromhex(hx), dtype=torch.int8).clone()
    if k not in _ACT_TABLES:
        raise ValueError(f"act: 指数 k={k} 没有表 (支持 {ACT_K_RANGE.start}..{ACT_K_RANGE.stop - 1})")
    return _ACT_TABLES[k]


def act(x, k, dev=None):
    """int8 -> int8 的 GELU 查表。x 的真实值 = x * 2^k (k 是该层的静态激活指数); 输出的指数也是 k。"""
    t = _act_table(k).to(x.device)
    return t[(x.to(torch.int64) + 128).clamp(0, 255)]


# [Claude 12-06 第八轮] 宽 GELU (Model(wide_out=True)): 输入是 int @ 2^(k-8) (|x| <= 127*256), 输出同指数。
# 格点步长 h = 2^(k-4) (int8 格点再细分 16 份): T16_k[j+2048] = floor(gelu(j * h) * 2^(8-k) + 1/2), j = -2048..2048;
# 相邻格点之间线性插值: out = T[j] + floor(((T[j+1]-T[j]) * f + 8) / 16), j = floor(x/16), f = x - 16j。
# 插值误差 <= h^2/8 * max|gelu''| ~ 0.1 * h^2, 即 0.1 * 2^k 个 2^(k-8) 单位 (k=1: 0.2), 与 2^(k-8) 的舍入同量级。
# (只用 int8 格点 h = 2^k 时 k=0 的误差实测 19.6 个单位, 所以细分。)
# 表在 import 后第一次用到时由 mpmath (纯 Python, 60 位) 精确算出, 再对 sha256 校验 -> 各机器逐位相同, 不依赖 libm。
_ACT16_SHA256 = "ad95d42401b2bc1202a0e5ae15a5590ea3191adb4ded4361843949f40d28eaad"
_ACT16_TABLES: dict = {}


def _act16_all():
    import mpmath as mp
    mp.mp.dps = 40
    out = {}
    for k in ACT_K_RANGE:
        row = []
        for j in range(-2048, 2049):
            x = mp.mpf(j) * mp.mpf(2) ** (k - 4)
            g = x * (1 + mp.erf(x / mp.sqrt(2))) / 2
            row.append(int(mp.floor(g * mp.mpf(2) ** (8 - k) + mp.mpf(1) / 2)))
        out[k] = row
    return out


def _act16_table(k):
    if not _ACT16_TABLES:
        import hashlib as _h
        allt = _act16_all()
        dig = _h.sha256(b''.join(struct.pack('<4097i', *allt[j]) for j in sorted(allt))).hexdigest()
        assert _ACT16_SHA256 is None or dig == _ACT16_SHA256, f'act16 tables sha {dig}'
        for j, row in allt.items():
            _ACT16_TABLES[j] = torch.tensor(row, dtype=torch.int64)
    return _ACT16_TABLES[int(k)]


def act16(x, k):
    """宽 GELU: x 整数值 (float64/int) @ 2^(k-8) -> 整数值 float64 @ 2^(k-8)。"""
    t = _act16_table(k).to(x.device)
    xi = x.to(torch.int64)
    j = torch.div(xi, 16, rounding_mode='floor').clamp(-2048, 2047)
    f = xi - j * 16
    i = j + 2048
    t0, t1 = t[i], t[i + 1]
    return (t0 + torch.div((t1 - t0) * f + 8, 16, rounding_mode='floor')).to(torch.float64)


# [Claude 12-05 第七轮] GELU 导数表, 给 _ActFn.backward 用。D_k[q] = round(gelu'(q * 2^k) * 2^8), int16 小端。
# 由 scripts/gen_act_grad_tables.py 用 mpmath 60 位生成 (离最近 .5 舍入边界 0.0027), 各机器逐位相同。
# 反向: g * D_k[q] * 2^-8。D 是 10 位以内的整数, g 是 dyadic, 乘积在 float64 里精确 -> CPU == CUDA。
ACT_GRAD_FRAC = 8
_ACT_GRAD_HEX = {
    -8: "22002300230024002400250026002600270028002800290029002a002b002b002c002d002d002e002f002f00300031003100320033003300340035003600360037003800380039003a003a003b003c003c003d003e003f003f0040004100410042004300440044004500460047004700480049004a004a004b004c004c004d004e004f004f0050005100520053005300540055005600560057005800590059005a005b005c005c005d005e005f0060006000610062006300630064006500660067006700680069006a006b006b006c006d006e006e006f007000710072007200730074007500760076007700780079007a007a007b007c007d007e007e007f008000810082008200830084008500860086008700880089008a008a008b008c008d008e008e008f0090009100920092009300940095009500960097009800990099009a009b009c009d009d009e009f00a000a000a100a200a300a400a400a500a600a700a700a800a900aa00aa00ab00ac00ad00ad00ae00af00b000b100b100b200b300b400b400b500b600b600b700b800b900b900ba00bb00bc00bc00bd00be00bf00bf00c000c100c100c200c300c400c400c500c600c600c700c800c800c900ca00ca00cb00cc00cd00cd00ce00cf00cf00d000d100d100d200d300d300d400d500d500d600d700d700d800d800d900da00da00db00dc00dc00dd00dd00",
    -7: "ebffebffecffecffedffedffeeffeeffefffeffff0fff1fff1fff2fff3fff3fff4fff5fff5fff6fff7fff7fff8fff9fffafffafffbfffcfffdfffefffeffffff000001000200030004000500060007000800080009000a000b000c000d000f001000110012001300140015001600170018001a001b001c001d001e001f00210022002300240026002700280029002b002c002d002f0030003100330034003600370038003a003b003c003e003f004100420044004500470048004a004b004c004e004f005100530054005600570059005a005c005d005f006000620063006500670068006a006b006d006e007000720073007500760078007a007b007d007e008000820083008500860088008a008b008d008e0090009200930095009600980099009b009d009e00a000a100a300a400a600a700a900aa00ac00ad00af00b100b200b400b500b600b800b900bb00bc00be00bf00c100c200c400c500c600c800c900ca00cc00cd00cf00d000d100d300d400d500d700d800d900da00dc00dd00de00df00e100e200e300e400e500e600e800e900ea00eb00ec00ed00ee00ef00f000f100f300f400f500f600f700f800f800f900fa00fb00fc00fd00fe00ff0000010101020102010301040105010601060107010801090109010a010b010b010c010d010d010e010f010f011001110111011201120113011301140114011501",
    -6: "eaffeaffe9ffe9ffe8ffe8ffe8ffe7ffe7ffe6ffe6ffe6ffe5ffe5ffe4ffe4ffe4ffe3ffe3ffe3ffe2ffe2ffe2ffe1ffe1ffe1ffe0ffe0ffe0ffe0ffe0ffe0ffdfffdfffdfffdfffdfffdfffdfffdfffdfffdfffdfffdfffe0ffe0ffe0ffe0ffe1ffe1ffe1ffe2ffe2ffe3ffe3ffe4ffe4ffe5ffe6ffe6ffe7ffe8ffe9ffeaffebffecffedffeeffeffff0fff1fff3fff4fff5fff7fff8fffafffbfffdfffeff0000020004000600080009000b000d00100012001400160018001b001d001f0022002400270029002c002f003100340037003a003c003f004200450048004b004e005100540057005a005d006000630067006a006d007000730076007a007d008000830086008a008d0090009300960099009d00a000a300a600a900ac00af00b200b500b800bb00be00c100c400c600c900cc00cf00d100d400d700d900dc00de00e100e300e500e800ea00ec00ee00f000f300f500f700f800fa00fc00fe0000010201030105010601080109010b010c010d010f0110011101120113011401150116011701180119011a011a011b011c011c011d011d011e011e011f011f011f0120012001200120012101210121012101210121012101210121012101210121012001200120012001200120011f011f011f011e011e011e011d011d011d011c011c011c011b011b011a011a011a0119011901180118011801170117011601",
    -5: "0000000000000000000000000000000000000000000000000000fffffffffffffffffffffffffffffffffffffffffffffefffefffefffefffefffefffdfffdfffdfffdfffcfffcfffcfffbfffbfffbfffafffafffafff9fff9fff8fff8fff7fff6fff6fff5fff4fff4fff3fff2fff2fff1fff0ffefffeeffeeffedffecffebffeaffe9ffe8ffe8ffe7ffe6ffe5ffe4ffe4ffe3ffe2ffe2ffe1ffe0ffe0ffe0ffdfffdfffdfffdfffdfffdfffe0ffe0ffe1ffe1ffe2ffe3ffe4ffe6ffe7ffe9ffebffedffeffff1fff4fff7fffafffdff0000040008000b001000140018001d00220027002c00310037003c00420048004e0054005a00600067006d0073007a00800086008d0093009900a000a600ac00b200b800be00c400c900cf00d400d900de00e300e800ec00f000f500f800fc0000010301060109010c010f01110113011501170119011a011c011d011e011f011f01200120012101210121012101210121012001200120011f011e011e011d011c011c011b011a011901180118011701160115011401130112011201110110010f010e010e010d010c010c010b010a010a0109010801080107010701060106010601050105010501040104010401030103010301030102010201020102010201020101010101010101010101010101010101010101010101000100010001000100010001000100010001000100010001",
    -4: "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fffffffffffffffffffffefffefffefffdfffdfffcfffcfffbfffafffafff9fff8fff6fff5fff4fff2fff1ffefffeeffecffeaffe8ffe7ffe5ffe4ffe2ffe1ffe0ffdfffdfffdfffe0ffe1ffe2ffe4ffe7ffebffeffff4fffaff000008001000180022002c00370042004e005a006700730080008d009900a600b200be00c900d400de00e800f000f800000106010c011101150119011c011e011f01200121012101210120011f011e011c011b011901180116011401120111010f010e010c010b010a01080107010601060105010401040103010301020102010201010101010101010101010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    -3: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fffffffffefffefffdfffcfffafff9fff6fff4fff1ffeeffeaffe7ffe4ffe1ffdfffdfffe1ffe4ffebfff4ff00001000220037004e00670080009900b200c900de00f00000010c0115011c011f01210121011f011c011901160112010f010c010a0107010601040103010201020101010101000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    -2: "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fffffefffdfffafff6fff1ffeaffe4ffdfffe1ffebff000022004e008000b200de00000115011f0121011c0116010f010a01060103010201010100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    -1: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fffffdfff6ffeaffdfffebff22008000de001501210116010a0103010101000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    0: "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000fdffeaffebff80001501160103010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    1: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000eaff80001601000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    2: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    3: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    4: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    5: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    6: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    7: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
    8: "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080000001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001",
}
_ACT_GRAD_SHA256 = "14007c6cb81af3a523c291e31b78f58508c04d1640813389a2f6d55027bccd55"
_ACT_GRAD_TABLES: dict = {}


def act_grad(x, k):
    """GELU 在 x * 2^k 处的导数, 以 float64 返回 (= D_k[x] * 2^-ACT_GRAD_FRAC, 精确 dyadic)。"""
    if not _ACT_GRAD_TABLES:
        import hashlib as _h
        assert _h.sha256(''.join(_ACT_GRAD_HEX[j] for j in sorted(_ACT_GRAD_HEX)).encode()).hexdigest() \
            == _ACT_GRAD_SHA256, "GELU 导数表被改动过"
        for j, hx in _ACT_GRAD_HEX.items():
            _ACT_GRAD_TABLES[j] = (torch.frombuffer(bytearray.fromhex(hx), dtype=torch.int16).clone()
                                   .to(torch.float64) * (2.0 ** -ACT_GRAD_FRAC))
    t = _ACT_GRAD_TABLES[int(k)].to(x.device)
    return t[(x.to(torch.int64) + 128).clamp(0, 255)]


# ---------------------------------------------------------------- E. 参考 Model (CP1B)
# 前向全程整数值: int8 激活 + 每层静态 2 的幂指数; 归约在 float64 上做 (整数值, 部分和 < 2^53
# -> 精确且与求和顺序/设备无关)。反向用 float64 autograd, 但每个量化边界都用 STE 把梯度再量化成
# int8 (stoch_round 无偏), 所以反向的矩阵乘全是 int8 x int8 -> 也是精确整数, CPU 与 CUDA 逐位相同。
#
# CP1B 相对 CP1 的差别 (根因见 CP1_REPORT §4):
#  1. 权重 scale: CP1 是固定的 2^kw (初始化时定死), 权重长到 int8 上限后量化饱和、整网退化。
#     现在【每次前向、每个张量】重新取 k = p2_scale_from_max(max|master|), int8 永远用满 [-127,127];
#     前向的反量化指数 = k + kw0 - FRAC, 反向把 dL/dq 乘 2^-k 换回 master 单位 (Adam 的 m/v 仍在
#     master 单位, 语义不变, lr 也不变)。master 不再夹在 ±127*256 (那个夹子正是"死区"+"顶到上限").
#  2. 激活 scale: CP1 只有 k_t/k_v 两条支路各一个, 且 act 表要求 k<=0。现在【每层一个】静态指数
#     (帧内不变, 逐行前向 == 整帧前向), 帧边界按上一帧训练/整帧前向观测到的 max 更新 —— 与
#     research/scripts/e21d_focus.py QUANT=2 的 a_s / update_static_scales 同口径。
#     编/解码两端跑同样的整数训练, 观测到的 max 逐位相同, 所以解码端能复现同一组指数。
#  3. 残差加: 两个操作数各自对齐到该 add 的静态指数, 用 int64 求和 (不提前饱和), 再 requant 到 int8。
#  4. GELU 表扩到 k in [-8, 8] (k>0 表示 |激活|>1), 去掉 k<=0 的硬上限。
#  5. 稳定性: 按帧号的整数 lr 衰减 (可选 half-life) + 帧边界权重收缩 (可选, Adam m/v 不动);
#     逐帧记录 CNN-alone / 权重饱和比例 / 激活裁剪比例 / 每层 k 变化。

K_LOGIT = -7                    # 输出层指数: 1 单位 = 2^-7 nat
LOGIT_SCALE = float(1 << -K_LOGIT)
SEED_GRAD = 0x2A3B4C5D          # 梯度随机舍入种子
CALIB_ROWS = 96
CALIB_SEED = 0xC0FFEE
K_ACT_MIN, K_ACT_MAX = -8, 8    # act 表覆盖的指数范围 (与 ACT_K_RANGE 一致)
GRAD_P = 43                     # dL/d(master) 的全局定点移位: 常量, 不进 Adam 语义, 只影响整数分辨率
# [Claude 12-05 第七轮] 33 -> 43: 反向雅可比修好后, 在 33 下梯度整数的中位数只有 1-7 (t_in/v_in 42% 是 0),
# 整数 Adam 的舍入误差压过了真实梯度 (cp1b/diag_gint.py)。+10 位后 max|g| ~ 2^23 (out.w), 仍 < G_SAFE。
# 溢出余量: |g| <= 2^26 -> g^2 <= 2^52, 999*v < 2^62; m*lr_q <= 2^26 * 2^18 = 2^44。
G_SAFE = 1 << 26                # 梯度整数上限 (防止 int64 平方溢出)
CALIB_ITERS = 8
LOG_GRAD = False                # 调试: 记录 max|dL/dmaster| (cp1b/probe.py 打开)


@__import__('functools').lru_cache(maxsize=64)
def adam_bc_q16(t: int) -> int:
    """[Claude 12-05 第七轮] Adam bias correction 的 lr 系数, Q16: floor(2^16 * sqrt(1-b2^t) / (1-b1^t))。

    研究版 torch.optim.Adam 带 bias correction; IntMaster.adam_step 没有, 于是整数版前 ~25 帧的有效步长是
    研究版的 1.6-6 倍 (t=10 步时 6.5 倍, t=500 时 1.6 倍, t=2000 时 1.08 倍)。b1=B1_Q/1000, b2=B2_Q/1000
    是有理数, 这里全用 Python 大整数精确算 (isqrt), 与机器无关。t 大了以后系数趋于 1, 直接返回 2^16。
    """
    t = int(t)
    if t >= 20000:
        return 1 << 16
    p = 1000 ** t
    one_m_b2 = p - B2_Q ** t                   # (1 - b2^t) * 1000^t
    one_m_b1 = p - B1_Q ** t                   # (1 - b1^t) * 1000^t
    # sqrt(one_m_b2 / p) / (one_m_b1 / p) = sqrt(one_m_b2 * p) / one_m_b1
    return min(1 << 16, math.isqrt((one_m_b2 * p) << 32) // one_m_b1)


def _ceil_log2_ratio(max_abs, lim=127):
    """最小整数 k 使 lim * 2^k >= max_abs (max_abs 是精确整数)。"""
    max_abs = int(max_abs)
    if max_abs <= lim:
        return 0
    v = (max_abs + lim - 1) // lim
    return (v - 1).bit_length()


def _rq_i64(acc, shift):
    """round-to-nearest(acc / 2^shift), 不 clamp, 返回 int64。shift < 0 时左移 (精确)。"""
    ai = acc.to(torch.int64)
    if shift == 0:
        return ai
    if shift < 0:
        assert shift > -40, f'_rq_i64: 左移 {shift} 位太多'
        return ai << (-shift)
    return torch.div(ai + (1 << (shift - 1)), 1 << shift, rounding_mode='floor')


def _requant8(acc, shift):
    """int8 重新量化 (对称 ±127), 以 float64 返回 (整数值, 便于 autograd 使用)。"""
    return _rq_i64(acc, shift).clamp(-127, 127).to(torch.int8).to(torch.float64)


def _grad_q(g, salt, step):
    """STE 梯度量化: -> int8 * 2^k (精确 dyadic)。k 取"刚好装下 max|g|"的 2 的幂,
    低 8 位用 stoch_round 做无偏随机舍入; 纯整数/精确 2 的幂运算 -> CPU==CUDA, 同 (salt, step) 可复现。

    [实测] int16 + 最近舍入 (15 位) 反而更差: 前 6 帧 CNN-alone 3,602/3,427 B vs 这里 3,061/2,966 B,
    所以保留 int8 + 无偏随机舍入 (随机舍入比多出的 7 位更值钱)。"""
    q, k = _grad_q2(g, salt, step)
    return q * (2.0 ** k)


def _grad_q2(g, salt, step):
    """[Claude 12-06 CP2] _grad_q 拆成 (int8 尾数 float64, 指数 k): _grad_q = q * 2^k, 逐位相同。
    快路径的卷积反向直接吃整数尾数 q (|q| <= 127), 再把 2^k 乘进雅可比 (2 的幂, float64 精确)。"""
    mf = float(g.abs().max())
    if mf == 0.0:
        return g, 0
    mant, ex = math.frexp(mf)                       # mf = mant * 2^ex, 0.5 <= mant < 1
    k = ex - 6 if mant > 0.9921875 else ex - 7      # 127 * 2^k >= mf
    k = max(-480, min(480, k))
    t = torch.floor(g * (2.0 ** -k) * 256.0 + 0.5).to(torch.int64)   # |t| <= 127*256, 精确
    q = stoch_round(t.reshape(-1), 8, SEED_GRAD, (int(salt) * 7919 + int(step)) & 0xFFFFFF)
    return q.view(t.shape).to(torch.float64), k


def _master_q(g, ks):
    """dL/dq (q 是 int8 值) -> dL/d(master) 的整数, 带 1/2^k 链式因子 (修 CP1 的最大缺陷之一)。

    master ≈ q * 2^k  =>  dL/dmaster = dL/dq * 2^-k。乘一个【全局常量】2^GRAD_P 只为整数分辨率,
    对所有张量/所有步都一样, Adam 的 m/sqrt(v) 对它不变 -> 不改 Adam 语义。
    CP1 的做法是按本步 max|g| 归一到 2^20, 那等于把每步梯度的真实幅度抹掉 (退化成 sign-SGD 式的更新)。
    """
    p = GRAD_P - int(ks)
    mul = float(1 << p) if p >= 0 else 2.0 ** p
    return torch.floor(g * mul + 0.5).to(torch.int64).clamp(-G_SAFE, G_SAFE)


# 训练/前向时累积"本帧每一层需要的激活指数"; 帧边界一次性更新 (帧内绝不改 -> 逐行 == 整帧)。
OBS = None


def _obs(name, mx, nclip, numel, kb):
    """记录一层本帧观测: 未裁剪的 max、裁剪元素数、元素数、累加器指数 -> 需要的输出指数。"""
    if mx <= 0 or numel == 0:
        return
    need = int(kb) + _ceil_log2_ratio(int(mx))
    o = OBS.get(name)
    if o is None:
        OBS[name] = {'need': need, 'nclip': int(nclip), 'numel': int(numel)}
    else:
        if need > o['need']:
            o['need'] = need
        o['nclip'] += int(nclip)
        o['numel'] += int(numel)          # [Claude 12-05 第七轮] 原来取 max, 而 nclip 是累加 -> 裁剪"比例"可以 >1 (只影响日志)


def _add_k(x, kx, y, ky, kout, stats=None, grp=None, name=''):
    """残差加: x(2^kx) + y(2^ky) -> int8 @ 2^kout。

    先在【自然指数】kmax = max(kx,ky) 上对齐求和 (左移精确 / 右移舍入), 用未裁剪的和算"需要多粗的
    kout" (这样 need 与当前 kout 无关 -> 帧边界既能加粗也能细化, 不会单向漂), 再 requant 到 kout。
    """
    kx, ky, kout = int(kx), int(ky), int(kout)
    kmax = max(kx, ky)
    assert kout >= kmax, (name, kx, ky, kout)      # 由 Model._enforce_add_scales 保证
    s = _AlignFn.apply(x, kmax - kx) + _AlignFn.apply(y, kmax - ky)
    if stats is not None or OBS is not None:
        mxu = int(s.abs().max().item())            # 1 次 host 同步
        nc = int((s.abs() > 127).sum().item()) if mxu > 127 else 0
        if stats is not None:
            stats.setdefault(grp, []).append((kmax, mxu, int(s.numel()), nc, name))
        if OBS is not None:
            _obs(name, mxu, nc, s.numel(), kmax)
    if kout > kmax:
        s = _AlignFn.apply(s, kout - kmax)
    # 注意: 这里必须用可微的 clamp, 不能用 _requant8 (它内部 .to(int8) 会把 autograd 图切断)。
    # s 本身已经是整数值的 float64, clamp 不破坏整数性。
    return torch.clamp(s, -127.0, 127.0)


def _add_w(x, kx, y, ky, kout, wb, stats=None, grp=None, name=''):
    """[Claude 12-06 第八轮] 宽残差加 (Model(wide=wb)): x(2^kx) + y(2^ky) -> 整数 @ 2^(kout-wb), |.| <= 127*2^wb。

    kx/ky 是操作数【单位】的指数 (宽流是 kadd-wb, 窄 int8 是 ka)。两个操作数直接对齐到 kw = kout-wb
    (比 kw 粗的左移 = 精确; 比 kw 细的右移舍入, 只发生在支路输出比流小 2^wb 倍以上时)。
    观测口径与 _add_k 相同: need = 让和装进 int8 的【窄】指数 (= kw + ceil_log2(max/127)), 所以 kadd 的含义不变,
    只是流本身多带 wb 位小数; 下游卷积读它时用 _to8 舍到 int8 @ kadd (与研究版 QConv2d 输入量化同口径)。
    """
    kx, ky, kout, wb = int(kx), int(ky), int(kout), int(wb)
    kw = kout - wb
    lim = 127 << wb
    s = _AlignFn.apply(x, kw - kx) + _AlignFn.apply(y, kw - ky)
    if stats is not None or OBS is not None:
        mxu = int(s.abs().max().item())
        nc = int((s.abs() > lim).sum().item()) if mxu > lim else 0
        if stats is not None:
            stats.setdefault(grp, []).append((kw, mxu, int(s.numel()), nc, name))
        if OBS is not None:
            _obs(name, mxu, nc, s.numel(), kw)
    return torch.clamp(s, -float(lim), float(lim))


def _to8(x, ke, k):
    """[Claude 12-06 第八轮] 宽流 (单位 2^ke) -> int8 @ 2^k (k >= ke); ke == k (窄流 / wide=0) 时原样返回。"""
    ke, k = int(ke), int(k)
    if ke == k:
        return x
    return torch.clamp(_AlignFn.apply(x, k - ke), -127.0, 127.0)


class _ConvFn(torch.autograd.Function):
    """y = requant(conv(pad(x), w) + b*2**sb, shift); 反向: int8 量化梯度 -> 精确整数 dx/dw/db。

    depthwise 由形状自动识别 (w.shape[1] == 1 且 w.shape[0] == x.shape[1])。
    shift = k_out - (k_in + kw_eff) 每步都可能变 (因为权重的 2 的幂 scale 每步重算), 但 k_out 帧内不变。
    """

    @staticmethod
    def forward(ctx, x, w, b, shift, sb, pad, salt, step, stats, name, grp, kb, dil=1, wb=0):
        if pad is not None:
            x = torch.nn.functional.pad(x, pad)
        groups = x.shape[1] if (w.shape[1] == 1 and w.shape[0] == x.shape[1]) else 1
        ctx.groups, ctx.dil = groups, dil
        acc = (_conv2d_f32 if FAST32 else conv2d)(x, w, dilation=dil, groups=groups)   # [Claude 12-06 CP2]
        if b is not None:
            if sb >= 0:                       # 偏置指数 <= 累加器指数 -> 左移 (精确)
                acc = acc + b.view(1, -1, 1, 1) * float(1 << sb)
            else:                             # 否则右移 (dyadic, 精确)
                acc = acc + torch.floor(b.view(1, -1, 1, 1) * (2.0 ** sb) + 0.5)
        # [Claude 12-06 第八轮] wb > 0 (wide_out): 输出多留 wb 位小数, 上限 127*2^wb; need 仍按窄指数记
        shift = int(shift) - int(wb)
        lim = 127 << int(wb)
        rau = _rq_i64(acc, shift)             # 未 clamp 的 requant 值 (用它算"需要多粗的 k")
        if stats is not None or OBS is not None:
            # 只做 1 次 host 同步: 先取 max, 真的越界了才数裁剪元素 (每个 .item() 都是一次 GPU sync)
            mxu = int(rau.abs().max().item())
            nc = int((rau.abs() > lim).sum().item()) if mxu > lim else 0
            if stats is not None:
                stats.setdefault(grp, []).append((int(kb), mxu, int(acc.numel()), nc, name))
            if OBS is not None:
                _obs(name, mxu, nc, acc.numel(), kb + int(shift))
        ctx.save_for_backward(x, w)
        ctx.shift, ctx.sb, ctx.salt, ctx.step, ctx.pad = shift, sb, salt, step, pad
        if lim == 127:
            return rau.clamp(-127, 127).to(torch.int8).to(torch.float64)
        return rau.clamp(-lim, lim).to(torch.float64)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gq, kg = _grad_q2(g, ctx.salt, ctx.step)        # [Claude 12-06 CP2] gq 是整数尾数, 2^kg 并进雅可比
        # 真正的 STE 雅可比: y = (x·w)/2^shift (+ b*2^(sb-shift))，所以
        #   dy/dw = x/2^shift, dy/db = 2^(sb-shift), dy/dx = w/2^shift。
        # CP1 没除这个 2^shift, 于是每层的梯度被放大 2^shift 倍, 九层反向累计到 1e24
        # (靠 _master_q 的 per-tensor 归一化掩盖); 现在必须乘回来, 否则 dL/dq 不是真实梯度,
        # 给 Adam 的 1/2^k 链式因子也就没有意义, 而且 5e24 会直接溢出 int64。
        jac = 2.0 ** (kg - int(ctx.shift))
        jb = 2.0 ** (kg + int(ctx.sb) - int(ctx.shift))
        gi, gw = (_conv2d_grad_input_f32, _conv2d_grad_weight_f32) if FAST32 else (conv2d_grad_input, conv2d_grad_weight)
        dx = gi(gq, w, tuple(x.shape), dilation=ctx.dil, groups=ctx.groups) * jac
        dw = gw(x, gq, tuple(w.shape), dilation=ctx.dil, groups=ctx.groups) * jac
        db = gq.sum(dim=(0, 2, 3)) * jb
        if ctx.pad is not None:
            l, r, t, bm = ctx.pad
            dx = dx[:, :, t:dx.shape[2] - bm, l:dx.shape[3] - r]
        return dx, dw, db, None, None, None, None, None, None, None, None, None, None, None


class _HeadFn(torch.autograd.Function):
    """输出头: 1x1 conv + bias, 只移位不 clamp (logits 是 int32 量级)。"""

    @staticmethod
    def forward(ctx, x, w, b, shift, sb, salt, step):
        acc = (_conv2d_f32 if FAST32 else conv2d)(x, w)   # [Claude 12-06 CP2]
        if b is not None:
            if sb >= 0:
                acc = acc + b.view(1, -1, 1, 1) * float(1 << sb)
            else:
                acc = acc + torch.floor(b.view(1, -1, 1, 1) * (2.0 ** sb) + 0.5)
        ctx.save_for_backward(x, w)
        ctx.shift, ctx.sb, ctx.salt, ctx.step = shift, sb, salt, step
        return _rq_i64(acc, shift).to(torch.float64)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gq, kg = _grad_q2(g, ctx.salt, ctx.step)        # [Claude 12-06 CP2] 同 _ConvFn
        jac = 2.0 ** (kg - int(ctx.shift))             # 同 _ConvFn: logits = acc/2^shift
        jb = 2.0 ** (kg + int(ctx.sb) - int(ctx.shift))
        gi, gw = (_conv2d_grad_input_f32, _conv2d_grad_weight_f32) if FAST32 else (conv2d_grad_input, conv2d_grad_weight)
        dx = gi(gq, w, tuple(x.shape)) * jac
        dw = gw(x, gq, tuple(w.shape)) * jac
        db = gq.sum(dim=(0, 2, 3)) * jb
        return dx, dw, db, None, None, None, None


class _ActFn(torch.autograd.Function):
    """GELU 查表 (int8 -> int8, 同指数)。

    [Claude 12-05 第七轮 修] 反向原来是恒等 (把 GELU 导数当成 1)。研究版 nn.GELU 的导数在负半边接近 0,
    恒等反向等于让"已经关掉的单元"也收梯度: 同一组权重下, 与研究版浮点梯度的逐张量余弦中位数只有 0.57,
    有几层是负的 (cp1b/diag_grad.py)。现在乘 gelu'(x * 2^k) 的冻结表 (act_grad)。输入输出同一个指数,
    所以整数单位下的雅可比就是 gelu' 本身。
    """

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = int(k)
        return act(x.to(torch.int8), k).to(torch.float64)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * act_grad(x, ctx.k), None


class _ActWFn(torch.autograd.Function):
    """[Claude 12-06 第八轮] 宽 GELU (act16), 输入输出同为 2^(k-8)。反向: gelu' 表取最近的 int8 格点。"""

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = int(k)
        return act16(x, k)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        q = torch.div(x.to(torch.int64) + 128, 256, rounding_mode='floor').clamp(-127, 127)
        return g * act_grad(q.to(torch.float64), ctx.k), None


class _AlignFn(torch.autograd.Function):
    """指数对齐: x(2^k_from) -> round(x / 2**(k_to-k_from)) (2^k_to)。

    [Claude 12-05 第七轮 修] 反向原来是恒等, 理由是"整张量同一个缩放, Adam 每张量归一化看不出来"。
    但对齐发生在残差加的两个操作数上, 两条支路的 s 不同, 汇合后的梯度比例就错了 2^s 倍, 一层层往回累积
    (同权重对比: 早期层梯度大了 10-4500 倍, 方向也偏)。整数单位下 y = x / 2^s, 所以 dy/dx = 2^-s
    (2 的幂, float64 精确)。
    """

    @staticmethod
    def forward(ctx, x, s):
        ctx.s = int(s)
        if s == 0:
            return x
        return _rq_i64(x, s).to(torch.float64)

    @staticmethod
    def backward(ctx, g):
        return (g if ctx.s == 0 else g * (2.0 ** -ctx.s)), None


class Model:
    """E21 参考整数 CNN (CP1B)。width=48 与 net_spec() 一致 (55,061 参数)。

    forward(tin, cin)             -> (B,5,H,W) 整数值 logits (单位 2^K_LOGIT nat)
    train_step(tin, cin, tgt, w)  -> 整数 loss = round(CE_nats * 256)
    update_act_scales()           -> 帧边界: 每层激活指数 <- 上一帧观测到的 max (与解码端同步)
    set_lr_ref(lr_ref)            -> 帧边界: 整数 lr 衰减
    state_hash()                  -> IntMaster 状态 + 每层指数 + lr + PRNG 计数器
    """

    TIN = CH_TEMPORAL          # 27
    CIN = CH_CURRENT - 1       # 5 (全 1 通道由 forward 内部补)
    LOGIT_SCALE = LOGIT_SCALE

    def __init__(self, width=48, seed=0, device='cuda', lr=1e-3, kpad=0, adam_bc=False, khyst=True, wide=0, sr_update=False, wide_out=False):
        self.width = int(width)
        self.seed = int(seed)
        self.device = device
        self.lr_ref0 = max(1, int(round(256.0 * float(lr) / 1e-3)))   # 真实 lr=1e-3 时 = 256
        self.lr_ref = self.lr_ref0
        self.spec = net_spec(self.width)
        self.shapes = param_shapes(self.spec)
        st = ParamStore()
        st.init_from_seed(self.spec, seed=(SEED + 7919 * self.seed) & 0x7FFFFFFF)
        # kw0 = 初始化时该张量 int8 的指数。master 的单位永远是 2^(kw0-FRAC) 的真实权重,
        # 所以它是常量: 每步变化的只是"用 master 的哪几位"(k_step), lr_q 只依赖 kw0。
        self.kw0 = {n: int(st.k[n]) for n in self.shapes}
        im = IntMaster(self.shapes, seed=self.seed, device=device)
        for n in self.shapes:
            im.master[n] = (st.q[n].to(torch.int32) << FRAC).to(im.master[n].device).contiguous()
        self.im = im
        self.step = 0                     # PRNG/优化器步计数 (state_hash 的一部分)
        self.act_names = [l.name for l in self.spec if l.kind in ('conv', 'dwconv', 'linear')]
        self.add_names = [l.name for l in self.spec if l.kind == 'add']
        self.ka = {n: K_ACT_MIN for n in self.act_names}       # 每层激活指数 (帧内静态)
        self.kadd = {n: K_ACT_MIN for n in self.add_names}     # 每个 add 的输出指数 (帧内静态)
        self.salt = {n: i for i, n in enumerate(sorted(self.shapes))}
        self.k_t, self.k_v = K_ACT_MIN, K_ACT_MIN             # 仅日志用 (支路起点)
        self.kpad = int(kpad)             # 激活指数额外留几个八度余量
        self.lr_q = self._lr_q()
        self.adam_bc = bool(adam_bc)      # [Claude 12-05 第七轮] True: 与研究版一样带 bias correction (adam_bc_q16)
        # [Claude 12-06 第八轮] 两个与研究版 QUANT=2 的差别做成开关 (默认 = 旧行为, 逐位不变):
        #   khyst=False: 帧边界激活指数直接取 need (研究版 update_static_scales 口径), 不留 1 个八度的死区
        #   wide=WB>0  : 残差流 (所有 add 的输出) 多带 WB 位小数 (int8 -> 最多 int16), 只在进卷积/头时
        #                才 requant 到 int8 @ kadd —— 研究版的残差流是 float, 只在 QConv2d 输入处量化一次,
        #                int8 残差流则每个 add 都舍入一次, 误差沿 3+13 个 add 累积。
        self.khyst = bool(khyst)
        self.wb = int(wide)
        self.sr_update = bool(sr_update)   # [Claude 12-06 第八轮] 主权重更新量随机舍入 (IntMaster.adam_step sr_salt)
        assert 0 <= self.wb <= 8
        # [Claude 12-06 第八轮] wide_out: 进残差流的卷积输出 (t_in/v_in/t_pw/v_pw + GELU, v_mix) 也多带 8 位,
        # GELU 用 act16 插值 —— 研究版这些都是 float, 直到下一个 QConv2d 输入才量化。需要 wide=8。
        self.wo = bool(wide_out)
        assert not self.wo or self.wb == 8
        self.loss_bits = 0.0
        self.obs = {}                     # OBS 累积目标
        self.grad_log = {}                # 调试: 最近一步的 max|dL/dmaster|
        self._calibrate()

    # ---------------------------------------------------------------- 权重
    def _lr_q(self):
        """每张量的整数 Adam lr (master 单位): lr_ref * 2^(-kw0) <=> 真实 lr = lr_ref * 2^-FRAC。"""
        return {n: max(1, (self.lr_ref << (-k)) if k < 0 else (self.lr_ref >> k))
                for n, k in self.kw0.items()}

    def set_lr_ref(self, lr_ref):
        """帧边界改 lr (整数, 由帧号确定性算出 -> 解码端可复现)。Adam m/v 不动。"""
        self.lr_ref = max(1, int(lr_ref))
        self.lr_q = self._lr_q()

    def quant_w(self):
        """int32 Q8 主权重 -> (int8, k) 每张量每步的 2 的幂 scale (int_master.quantize_master)。"""
        return self.im.quantized()

    def _wl(self):
        qk = self.quant_w()
        wq, kwe, ks = {}, {}, {}
        for n in self.shapes:
            q, k = qk[n]
            wq[n] = q.to(torch.float64).requires_grad_(True)
            ks[n] = int(k)
            kwe[n] = int(k) + self.kw0[n] - FRAC       # 该张量 int8 单位的真实指数
        return wq, kwe, ks

    # ---------------------------------------------------------------- 前向
    def _conv(self, x, wl, name, k_in, k_out, pad, stats=None, gelu=True, grp='t', dil=1, wo=False):
        wq, kwe, ks = wl
        wn, bn = name + '.w', name + '.b'
        kb = int(k_in) + kwe[wn]
        shift = int(k_out) - kb
        w = wq[wn]
        if w.dim() == 2:                 # linear/head 权重按 1x1 卷积处理 (与 net_spec 的形状一致)
            w = w.view(w.shape[0], w.shape[1], 1, 1)
        y = _ConvFn.apply(x, w, wq[bn], shift, kwe[bn] - kb, pad,
                          self.salt[wn], self.step, stats, name, grp, kb, dil, 8 if wo else 0)
        if gelu:
            y = _ActWFn.apply(y, int(k_out)) if wo else _ActFn.apply(y, int(k_out))
        return y

    def _forward(self, tin, cin, wl, stats=None, head=True):
        wq, kwe, ks = wl
        x = tin if tin.is_floating_point() else tin.to(torch.float64)
        c = cin if cin.is_floating_point() else cin.to(torch.float64)
        B, _, Hh, Ww = x.shape
        if c.shape[1] == self.CIN:      # 补"全 1"通道 (研究版 6 通道)
            c = torch.cat([c, torch.full((B, 1, Hh, Ww), float(INPUT_ONE), dtype=torch.float64,
                                         device=c.device)], 1)
        c = torch.nn.functional.pad(c, (0, 0, 1, 0))[:, :, :Hh]      # 当前帧整体下移一行 (竖直因果)
        # 时间支路 (3 块, a = a + gelu(pw(dw(a)))) —— 每层自己的激活指数
        # [CP1B 修] 块内【只有一个 GELU】(在 pw 之后), 与 net_spec / research Net 的
        #   Sequential(dw, pw, GELU) 一致。CP1 的实现给 dw 输出也套了一次 GELU (= 每块两个),
        #   等于先把 dw 的负半边清零再进 1x1 —— 与 research 的架构不同, 是 int8 版比 research
        #   差 2x 的主要原因之一 (见 diag_layers.py 的逐层对比)。
        # [Claude 12-06 第八轮] ae/ve/ue = 流张量【单位】的指数: wide=0 时恒等于 ka/kv/ku (逐位同旧版);
        # wide=wb 时 add 输出带 wb 位小数, 进卷积前 _to8 舍回 int8 @ kadd。
        wb = self.wb
        wo, w8 = self.wo, (8 if self.wo else 0)      # wide_out: 进流的卷积输出单位 = 2^(k_out-8)
        add = _add_k if wb == 0 else (lambda x_, kx_, y_, ky_, ko_, *r: _add_w(x_, kx_, y_, ky_, ko_, wb, *r))
        ka = self.ka['t_in']
        a = self._conv(x, wl, 't_in', INPUT_K, ka, (1, 1, 1, 1), stats, True, 't', wo=wo)
        ae = ka - w8
        for i, d in enumerate((1, 2, 4)):
            kd = self.ka[f't_dw{i}']
            y = self._conv(_to8(a, ae, ka), wl, f't_dw{i}', ka, kd, (d, d, d, d), stats, False, 't', dil=d)
            kp = self.ka[f't_pw{i}']
            y = self._conv(y, wl, f't_pw{i}', kd, kp, None, stats, True, 't', wo=wo)
            kn = self.kadd[f't_res{i}']
            a = add(a, ae, y, kp - w8, kn, stats, 't', f't_res{i}')
            ka, ae = kn, kn - wb
        a8 = _to8(a, ae, ka)                       # v_mix 的输入 (6 次复用, 只舍一次)
        # 竖直支路 (6 块, v = v + gelu(pw(dw(v + 1x1(a))))), 只有上方 padding
        kv = self.ka['v_in']
        v = self._conv(c, wl, 'v_in', INPUT_K, kv, (2, 2, 2, 0), stats, True, 'v', wo=wo)
        ve = kv - w8
        for i, d in enumerate((1, 2, 4, 8, 1, 2)):
            km = self.ka[f'v_mix{i}']
            m = self._conv(a8, wl, f'v_mix{i}', ka, km, None, stats, False, 'v', wo=wo)
            ku = self.kadd[f'v_tmix{i}']
            u = add(v, ve, m, km - w8, ku, stats, 'v', f'v_tmix{i}')
            kd = self.ka[f'v_dw{i}']
            y = self._conv(_to8(u, ku - wb, ku), wl, f'v_dw{i}', ku, kd, (d, d, d, 0), stats, False, 'v', dil=d)
            kp = self.ka[f'v_pw{i}']
            y = self._conv(y, wl, f'v_pw{i}', kd, kp, None, stats, True, 'v', wo=wo)
            kn = self.kadd[f'v_res{i}']
            v = add(v, ve, y, kp - w8, kn, stats, 'v', f'v_res{i}')
            kv, ve = kn, kn - wb
        kva = self.kadd['va']
        va = _to8(add(a, ae, v, ve, kva, stats, 'va', 'va'), kva - wb, kva)
        if not head:
            return va
        w = wq['out.w']
        if w.dim() == 2:
            w = w.view(w.shape[0], w.shape[1], 1, 1)
        kb = kva + kwe['out.w']
        return _HeadFn.apply(va, w, wq['out.b'], K_LOGIT - kb, kwe['out.b'] - kb,
                             self.salt['out.w'], self.step)

    def forward(self, tin, cin, wl=None):
        """整帧前向 (无梯度调用时也累积 OBS: 解码端做同样的整帧前向, 所以观测逐位相同)。"""
        global OBS
        if wl is not None or OBS is not None:
            return self._forward(tin, cin, self._wl() if wl is None else wl)
        OBS = self.obs
        try:
            return self._forward(tin, cin, self._wl())
        finally:
            OBS = None

    # ---------------------------------------------------------------- 训练
    def train_step(self, tin, cin, target, weight):
        global OBS
        wl = self._wl()
        OBS = self.obs
        try:
            lo = self._forward(tin, cin, wl)
        finally:
            OBS = None
        logp = torch.log_softmax(lo * (2.0 ** K_LOGIT), dim=1)       # 单位: nat
        w = weight.to(torch.float64)
        ce = -(logp.gather(1, target.long()[:, None]).squeeze(1) * w).sum() / w.sum()
        ce.backward()
        wq, kwe, ks = wl
        bc = adam_bc_q16(self.step + 1) if self.adam_bc else 1 << 16
        for n in self.shapes:
            g = wq[n].grad
            if g is None:
                continue
            gq = _master_q(g.detach(), ks[n])
            if LOG_GRAD:
                self.grad_log[n] = int(gq.abs().max())
            lq = self.lr_q[n] if bc == 1 << 16 else max(1, (self.lr_q[n] * bc) >> 16)
            self.im.adam_step({n: gq}, lr_q=lq,
                              sr_salt=((self.salt[n] * 7919 + self.step) & 0xFFFFFF) if self.sr_update else None)
        self.step += 1
        self.loss_bits = float(ce.detach()) / math.log(2.0)
        return int(round(float(ce.detach()) * 256.0))

    # ---------------------------------------------------------------- 帧边界
    def update_act_scales(self):
        """帧边界: 每层激活指数 <- 覆盖上一帧观测 max 的最小 2 的幂指数。

        与 research QUANT=2 的 update_static_scales 同口径 (那里是 a_s = _pow2_scale(a_max));
        加了 1 个八度的死区, 避免 max 在边界附近来回时指数每帧抖一次 (抖动 = 白丢 1 bit)。
        `need` 与当前 k 无关 (只和累加器指数/未裁剪 max 有关), 所以不会振荡。
        """
        out = {}
        for name in sorted(self.obs):
            o = self.obs[name]
            cur = self.kadd[name] if name in self.kadd else self.ka[name]
            need = int(o['need']) + self.kpad
            need = max(K_ACT_MIN, min(K_ACT_MAX, need))
            if need > cur or (not self.khyst and need < cur):
                new = need
            elif self.khyst and need <= cur - 2:
                new = need + 1                      # 留 1 个八度余量再降 (只降 2 个以上才动)
            else:
                new = cur
            if new != cur:
                out[name] = (cur, new, round(o['nclip'] / max(o['numel'], 1), 6))
                if name in self.kadd:
                    self.kadd[name] = new
                else:
                    self.ka[name] = new
        self.k_t, self.k_v = self.ka['t_in'], self.ka['v_in']
        self._enforce_add_scales()
        self.obs = {}
        return out

    def _enforce_add_scales(self):
        """帧边界不变式: 每个 add 的输出指数 >= 两个操作数的指数 (kadd >= max(kx, ky))。

        为什么需要: add 的 kadd 由"上一帧看到的和"决定, 而操作数的 ka 也在同一个帧边界被更新;
        若上游变粗而 kadd 没跟上, 输出就会落在 kadd 之外的指数上 -> 下游整条支路的尺度错掉 (静默坏掉)。
        只往上抬是安全的: 抬 kadd 等于让下游输入更粗一点 (少 1-2 bit), 不会裁剪 (累加值同比变小)。
        按前向的拓扑顺序一趟扫完即可 (抬 kadd 不会反过来影响任何 ka)。
        """
        n = 0
        ka = self.ka['t_in']
        for i in (0, 1, 2):
            need = max(ka, self.ka[f't_pw{i}'])
            if self.kadd[f't_res{i}'] < need:
                self.kadd[f't_res{i}'] = need
                n += 1
            ka = self.kadd[f't_res{i}']
        kv = self.ka['v_in']
        for i in range(6):
            need = max(kv, self.ka[f'v_mix{i}'])
            if self.kadd[f'v_tmix{i}'] < need:
                self.kadd[f'v_tmix{i}'] = need
                n += 1
            need = max(kv, self.ka[f'v_pw{i}'])
            if self.kadd[f'v_res{i}'] < need:
                self.kadd[f'v_res{i}'] = need
                n += 1
            kv = self.kadd[f'v_res{i}']
        need = max(ka, kv)
        if self.kadd['va'] < need:
            self.kadd['va'] = need
            n += 1
        return n

    def rescale(self, lim=120):
        """[CP1B] 已废弃: 权重 scale 现在是每步每张量动态的, 不需要帧边界降精度。保留为 no-op,
        以免旧调用点 (cp1/run_offline.py) 直接报错。"""
        return 0

    def shrink_weights(self, shift):
        """帧边界权重收缩 (类 L2): master -= round(master / 2^shift), Adam 的 m/v 不动。
        确定性整数操作, 编/解码两端同步。shift<=0 时不动。"""
        if not shift or shift <= 0:
            return 0
        half = 1 << (shift - 1)
        for n in self.shapes:
            m = self.im.master[n]
            d = torch.div(m + half, 1 << shift, rounding_mode='floor')
            m -= d.to(torch.int32)
        return 1

    def max_q(self):
        """每个张量 |master| 的最大值 (master 单位 / 256)。"""
        return {n: int(self.im.master[n].abs().max()) // (1 << FRAC) for n in self.shapes}

    def sat_ratio(self):
        """权重饱和比例: |q| == 127 的元素占比 (per-tensor 动态 scale 下应该 ~1/numel)。"""
        q = self.im.quantized()
        n127 = sum(int((v[0].to(torch.int64).abs() == 127).sum()) for v in q.values())
        tot = sum(int(v[0].numel()) for v in q.values())
        return (n127 / max(tot, 1)), n127, tot

    def act_clip(self):
        """最近一帧累积的激活裁剪比例 (最大的一层 + 总计)。"""
        nclip = sum(int(o['nclip']) for o in self.obs.values())
        tot = sum(int(o['numel']) for o in self.obs.values())
        worst = max((int(o['nclip']) / max(int(o['numel']), 1) for o in self.obs.values()), default=0.0)
        return worst, (nclip / max(tot, 1)), nclip, tot

    def state_hash(self):
        h = hashlib.sha256()
        h.update(self.im.state_hash().encode())
        h.update(struct.pack('<QQ', int(self.step), int(self.lr_ref) & 0xFFFFFFFF))
        for n in sorted(self.kw0):                     # 权重指数基准 + 每层激活指数
            h.update(n.encode() + struct.pack('<ii', int(self.kw0[n]), int(self.ka.get(n, 0))))
        for n in sorted(self.kadd):
            h.update(n.encode() + struct.pack('<i', int(self.kadd[n])))
        return h.hexdigest()

    # ---------------------------------------------------------------- 校准 (整数, 精确, 只跑一次)
    def _calibrate(self):
        """用合成数据 (随机类别图 + cmap(5=越界) + 全幅坐标) 跑整数前向, 迭代求每层激活指数。

        need 与当前 k 无关 (只取决于未裁剪的 acc max 和累加器指数), 所以从最细的指数出发 1-2 轮就收敛。
        纯整数 -> CPU/CUDA 相同的初始化状态哈希 (工具 D 节会核对)。
        """
        global OBS
        dev = self.device
        gen = torch.Generator().manual_seed(CALIB_SEED ^ ((self.seed * 2654435761) & 0x7FFFFFFF))
        mh, mw = CALIB_ROWS, W
        ys = torch.tensor([[coord_q(i, H)] for i in range(mh)], dtype=torch.float64).view(1, 1, mh, 1)
        xs = torch.tensor([coord_q(i, W) for i in range(W)], dtype=torch.float64).view(1, 1, 1, W)
        coords = torch.cat([ys.expand(1, 1, mh, W), xs.expand(1, 1, mh, W)], 1)

        def onehot(m):
            return torch.nn.functional.one_hot(m, NCLS).permute(0, 3, 1, 2).to(torch.float64) * INPUT_ONE

        def ohm5(m):        # 5 = 越界 -> 整张置零
            o = torch.nn.functional.one_hot(m.clamp(max=NCLS - 1), NCLS).permute(0, 3, 1, 2).to(torch.float64)
            return o * (m < NCLS).to(torch.float64) * INPUT_ONE

        t1 = torch.randint(0, NCLS, (1, mh, mw), generator=gen)
        t2 = torch.randint(0, NCLS, (1, mh, mw), generator=gen)
        cm = torch.randint(0, NCLS + 1, (1, 3, mh, mw), generator=gen)
        tin = torch.cat([onehot(t1), onehot(t2), ohm5(cm[:, 0]), ohm5(cm[:, 1]), ohm5(cm[:, 2]),
                         coords], 1).to(dev)
        cin = onehot(t1).to(dev)
        for it in range(CALIB_ITERS):
            OBS = {}
            try:
                with torch.no_grad():
                    self._forward(tin, cin, self._wl(), head=False)
                obs = OBS
            finally:
                OBS = None
            changed = 0
            for name, o in obs.items():
                need = max(K_ACT_MIN, min(K_ACT_MAX, int(o['need']) + self.kpad))
                if name in self.kadd:
                    if self.kadd[name] != need:
                        self.kadd[name] = need
                        changed += 1
                elif self.ka[name] != need:
                    self.ka[name] = need
                    changed += 1
            changed += self._enforce_add_scales()
            if it > 0 and changed == 0:
                break
        self._enforce_add_scales()
        self.k_t, self.k_v = self.ka['t_in'], self.ka['v_in']
