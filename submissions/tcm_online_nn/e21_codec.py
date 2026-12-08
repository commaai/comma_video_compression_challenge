"""
E21 token-stream encoder and decoder -- both sides share one training trajectory (Traj), bit-exactly.

Protocol (same as the offline simulation in cp1b/run_offline.py, with the "simulation-only" inputs
replaced by what the decoder really has):
  * model / training: nn_fast.FastModel(width 48, wide 8, wide_out, grad32, lr 2e-3), 20/10/6 steps
    per frame, lag 2 (frame t is coded with weights trained on data up to t-2; while frame t is coded
    the trainer consumes data up to t-1), replay window 16 frames, batches of 4 strips x 96 rows (the
    top 32 rows are context only), 25% uniform / 75% code-length-weighted strip sampling.
  * cmap / cmap2 / cmap3: TCM's own reprojection at the start of the map (tcm_get_context), not the
    offline cmaps.u8 (cmap2 differs on 27% of the pixels).
  * training weight: the per-pixel code length TCM itself accumulated while coding/decoding this frame
    (tcm_get_bits, Q4 integers), not the offline tcm_cost_nn.npy. weight = 16*bit + 128; row weight =
    256*sum(bits) + 1.
  * probabilities: integer log-softmax -> Q8 (nn_row.logits_to_q8); no floating-point exp/log.

Encoder: per frame [tcm_encode_prepare -> get_context -> full-frame forward -> Q8 -> 384 row encodes
-> get_bits -> one training step -> frame boundary].
Decoder: per frame [get_context -> frame start (temporal branch, full frame) -> enqueue training on a
low-priority stream -> 384 x (GPU one row -> CPU one row) -> end-of-frame full forward (OBS +
self-check) -> join training -> frame boundary]. Both sides write one log line per frame (Q8 hash,
loss, state hash) so a desync can be located to the frame.

usage:
  python e21_codec.py encode --frames 600 --out g.tcm --log enc.log
  python e21_codec.py decode g.tcm --out dec.u8 --log dec.log [--ref enc.log]
env: TCM_LIB = compiled tcm_row.so (cc -O2 -std=c11 -ffp-contract=off -fPIC -shared tcm_row/tcm_row.c)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.dirname(HERE)
RES = os.path.dirname(IMPL)
sys.path.insert(0, IMPL)
import nn_int as N            # noqa: E402
import nn_fast as NF          # noqa: E402
import nn_row as NR           # noqa: E402

H, W, NCLS = 384, 512, 5
WIN, BAND, CTX, BS, UNI, LAG = 16, 96, 32, 4, 0.25, 2
CFG = dict(width=48, seed=0, lr=2e-3, wide=8, wide_out=True, grad32=True)
SCHED = (20, 10, 6)
INFLIGHT = int(os.environ.get('E21_INFLIGHT', '2'))      # 解码端在途的训练步数上限


def steps_for(t):
    return SCHED[0] if t < 100 else SCHED[1] if t < 300 else SCHED[2]


class RNG:
    """确定性 LCG (与 run_offline.RNG 相同), 每帧用 (seed, t) 重新播种。"""

    def __init__(self, seed):
        self.s = int(seed) & ((1 << 64) - 1)

    def below(self, n):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (self.s >> 33) % int(n)


def coord_q(i, n):
    d = n - 1
    return (2 * (128 * i - 64 * d) + d) // (2 * d)


# ---------------------------------------------------------------- TCM (ctypes)
def load_lib(path=None):
    path = path or os.environ.get('TCM_LIB')
    if not path:
        raise SystemExit('set TCM_LIB to the compiled tcm_row.so')
    lib = ctypes.CDLL(path)
    u8p, i16p, vp = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16), ctypes.c_void_p
    sig = {
        'tcm_open': (vp, [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
        'tcm_open_encode': (vp, [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]),
        'tcm_close': (None, [vp]),
        'tcm_set_nn_probs': (ctypes.c_int, [vp, i16p]),
        'tcm_decode_row': (ctypes.c_int, [vp]),
        'tcm_get_context': (ctypes.c_int, [vp] + [u8p] * 5),
        'tcm_get_map': (ctypes.c_int, [vp, u8p]),
        'tcm_get_row': (ctypes.c_int, [vp, ctypes.c_int, u8p]),
        'tcm_get_bits': (ctypes.c_int, [vp, i16p]),
        'tcm_finish_map': (ctypes.c_int, [vp]),
        'tcm_encode_prepare': (ctypes.c_int, [vp, u8p, i16p]),
        'tcm_encode_row': (ctypes.c_int, [vp, u8p]),
        'tcm_finish_stream': (ctypes.c_int, [vp]),
        'tcm_get_stream': (ctypes.c_int, [vp, ctypes.POINTER(u8p), ctypes.POINTER(ctypes.c_size_t)]),
        'tcm_get_nmaps': (ctypes.c_int, [vp]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


def _p(a, t=ctypes.c_uint8):
    return a.ctypes.data_as(ctypes.POINTER(t))


def _ok(rc, what):
    if rc != 0:
        raise RuntimeError(f'{what} failed (rc={rc})')


# ---------------------------------------------------------------- 训练轨迹 (两端共用)
class Traj:
    """模型 + 已编/解出的帧 (GPU 上) + 采样 + 每帧训练调度 + 帧边界。编码端与解码端调用顺序相同 -> 状态逐位相同。"""

    def __init__(self, dev='cuda', nframes=600, train_stream=None):
        self.dev = dev
        self.m = NF.FastModel(device=dev, **CFG)
        self.tok = torch.zeros(nframes, H, W, dtype=torch.uint8, device=dev)
        self.cm = torch.zeros(nframes, 3, H, W, dtype=torch.uint8, device=dev)
        self.wt = torch.zeros(nframes, H, W, dtype=torch.int32, device=dev)
        self.rowi = np.zeros((nframes, H), np.int64)
        self.ar5 = torch.arange(NCLS, device=dev, dtype=torch.uint8).view(NCLS, 1, 1)
        self.ys = torch.tensor([coord_q(i, H) for i in range(H)], dtype=torch.int8, device=dev).view(H, 1).expand(H, W)
        self.xs = torch.tensor([coord_q(i, W) for i in range(W)], dtype=torch.int8, device=dev).view(1, W).expand(H, W)
        self.tin = {}                     # 帧号 -> (27, H, W) int8 (窗口内的帧)
        self.ts = train_stream
        self.ce = None
        self.losses = []

    def oh(self, x):
        """类别图 (..., H', W) uint8 -> one-hot * 64 int8 (类 5 = 越界 -> 全 0)。"""
        return (x.unsqueeze(-3) == self.ar5).to(torch.int8) * N.INPUT_ONE

    def frame_tin(self, t):
        """第 t 帧的时间支路输入 (与 run_offline.frame_inputs 同通道顺序): t-1, t-2 one-hot, cmap x3, y, x。"""
        z = torch.zeros(5, H, W, dtype=torch.int8, device=self.dev)
        a = self.oh(self.tok[t - 1]) if t >= 1 else z
        b = self.oh(self.tok[t - 2]) if t >= 2 else z
        c = self.oh(self.cm[t]).reshape(15, H, W) if t >= 1 else torch.zeros(15, H, W, dtype=torch.int8, device=self.dev)
        tin = torch.cat([a, b, c, self.ys[None], self.xs[None]], 0).contiguous()
        self.tin[t] = tin
        for k in [k for k in self.tin if k < t - WIN - 1]:
            del self.tin[k]
        return tin

    def put_cm(self, t, cms):
        self.cm[t].copy_(torch.from_numpy(cms), non_blocking=False)

    def put_frame(self, t, tok_np, bits_np):
        self.tok[t].copy_(torch.from_numpy(tok_np))
        self.wt[t].copy_(torch.from_numpy(bits_np.astype(np.int32) * 16 + 128))
        self.rowi[t] = bits_np.astype(np.int64).sum(1) * 256 + 1

    def plan(self, t):
        """第 t 帧要做的训练步 (hi = t-1): [(帧号 x4, 起始行 x4)] —— 与 run_offline 同一个 RNG 序列。"""
        hi = t - 1
        if hi < 0:
            return []
        rng = RNG((CFG['seed'] * 1000003 + t * 7919 + 13) & ((1 << 64) - 1))
        lo_fr = max(0, hi - WIN + 1)
        nfr = hi - lo_fr + 1
        out = []
        for _ in range(steps_for(t)):
            fr, y0 = [], []
            for _ in range(BS):
                f = lo_fr + rng.below(nfr)
                if rng.below(1000) < int(UNI * 1000):
                    r = rng.below(H)
                else:
                    cum = np.cumsum(self.rowi[f])
                    r = int(np.searchsorted(cum, rng.below(int(cum[-1]))))
                fr.append(f)
                y0.append(min(max(r - CTX - (BAND - CTX) // 2, 0), H - BAND))
            out.append((fr, y0))
        return out

    def batch(self, fr, y0):
        btin = torch.stack([self.tin[f][:, y:y + BAND] for f, y in zip(fr, y0)])
        bt = torch.stack([self.tok[f, y:y + BAND] for f, y in zip(fr, y0)])
        bcin = self.oh(bt)
        bwt = torch.stack([self.wt[f, y:y + BAND] for f, y in zip(fr, y0)]).clone()
        bwt[:, :CTX] = 0
        return btin, bcin, bt.long(), bwt

    def train_launch(self, fr, y0):
        """一步训练排进当前流 (不同步; FastModel.train_step 去掉了取 loss 的那次同步)。"""
        m = self.m
        tin, cin, tgt, wt = self.batch(fr, y0)
        if m.adam_bc or m.sr_update:
            raise NotImplementedError
        m._sync_step()
        if not m._flat_ok():
            m._flatten()
        key = m._graph_key(tin, cin, tgt, wt)
        if m._graph is None or m._graph[0] != key:
            self.ce = m._body(tin, cin, tgt, wt)
            m._capture(key, tin, cin, tgt, wt)
        else:
            _, gr, (st, sc, sg, sw), sce = m._graph
            st.copy_(tin); sc.copy_(cin); sg.copy_(tgt); sw.copy_(wt)
            gr.replay()
            self.ce = sce
        m.step += 1
        m._step_seen = m.step

    def frame_end(self, extra_obs):
        """帧边界 (训练已结束): 训练与整帧前向的 OBS 合并 -> 激活指数更新。返回 (loss bits, 指数变化数)。"""
        m = self.m
        m._flush_obs()
        NR.merge_obs(m.obs, extra_obs)
        loss = float(self.ce) / np.log(2.0) if self.ce is not None else float('nan')
        m.act_clip()
        kchg = m.update_act_scales()
        return loss, len(kchg)

    def snapshot(self):
        """本帧推理用的权重快照 (int8 尾数 + 指数; 新张量, 之后训练改主权重不影响它)。"""
        m = self.m
        if not m._flat_ok():
            m._flatten()
        return m._wl_fast()

    def state_hash(self):
        m = self.m
        h = hashlib.sha256()
        f = m._flat
        for k in ('master', 'm', 'v'):
            h.update(f[k].cpu().numpy().tobytes())
        h.update(struct.pack('<QQ', int(m.step), int(m.lr_ref)))
        h.update(json.dumps([sorted(m.ka.items()), sorted(m.kadd.items())]).encode())
        return h.hexdigest()[:16]


def q8_bytes(q8, tok_np):
    """CNN 单独编码这一帧的字节数 (Q8 口径)。"""
    g = q8[np.arange(H)[:, None], np.arange(W)[None], tok_np.astype(np.int64)]
    return -float(g.astype(np.float64).sum()) / 256 / 8


# ---------------------------------------------------------------- 编码
def encode(args):
    lib = load_lib()
    dev = args.device
    # [Claude 12-07] --tokens: 600 张 token 图 (.npy 或 N*384*512 的原始 uint8)。不给时沿用研究目录里的
    # research/out/e8_tokens157.npy —— 提交目录是平铺的, 那个相对路径不存在, compress.sh 会显式传入。
    tok_path = args.tokens or os.path.join(RES, 'out', 'e8_tokens157.npy')
    tok_all = (np.load(tok_path, mmap_mode='r') if tok_path.endswith('.npy')
               else np.memmap(tok_path, dtype=np.uint8, mode='r').reshape(-1, H, W))
    NFR = args.frames
    P = open(os.path.expanduser(args.params)).read().replace('\n', ' ').strip().encode()
    X = lib.tcm_open_encode(NFR, 1, P)
    if not X:
        raise SystemExit('tcm_open_encode failed')
    tr = Traj(dev, NFR)
    m = tr.m
    log = open(args.log, 'w') if args.log else None
    cbufs = [np.empty((H, W), np.uint8) for _ in range(5)]
    bits = np.empty((H, W), np.int16)
    probs = np.empty((H, W, NCLS), np.int16)
    T0 = time.time()
    own = 0.0
    t_tcm = t_nn = t_tr = 0.0
    for t in range(NFR):
        tt = time.time()
        mp = np.array(tok_all[t])
        _ok(lib.tcm_encode_prepare(X, _p(mp), _p(probs, ctypes.c_int16)), f'encode_prepare {t}')
        _ok(lib.tcm_get_context(X, *[_p(b) for b in cbufs]), f'get_context {t}')
        tr.put_cm(t, np.stack(cbufs[2:5]))
        a = time.time()
        tin = tr.frame_tin(t)
        wl = tr.snapshot()
        lo, q8 = NR.full_forward_q8(m, tin[None], tr.oh(torch.from_numpy(mp).to(dev))[None], wl)
        probs[:] = q8.cpu().numpy()
        b = time.time()
        for y in range(H):
            _ok(lib.tcm_encode_row(X, _p(mp[y])), f'encode_row {t} {y}')
        _ok(lib.tcm_finish_map(X), f'finish_map {t}')
        _ok(lib.tcm_get_bits(X, _p(bits, ctypes.c_int16)), f'get_bits {t}')
        c = time.time()
        tr.put_frame(t, mp, bits)
        for fr, y0 in tr.plan(t):
            tr.train_launch(fr, y0)
        loss, nk = tr.frame_end({})
        d = time.time()
        t_nn += b - a
        t_tcm += c - b
        t_tr += d - c
        cb = q8_bytes(probs, mp)
        own += cb
        rec = {'t': t, 'q8': hashlib.sha256(probs.tobytes()).hexdigest()[:16], 'state': tr.state_hash(),
               'cnn_B': round(cb, 2), 'tcm_bits_B': round(float(bits.astype(np.int64).sum()) / 128, 2),
               'loss': round(loss, 5), 'nkchg': nk, 'step': m.step, 'sec': round(d - tt, 3)}
        if log:
            log.write(json.dumps(rec) + '\n')
            log.flush()
        if t % 25 == 0 or t == NFR - 1:
            print(f"[enc] {t:4d} cnn {cb:7.1f} B (cum {own:9.1f}) tcm-bits {rec['tcm_bits_B']:7.1f} B loss {loss:.3f} "
                  f"nk {nk} | {time.time() - T0:6.0f}s (nn {t_nn:.0f} tcm {t_tcm:.0f} train {t_tr:.0f})", flush=True)
    _ok(lib.tcm_finish_stream(X), 'finish_stream')
    sp, sl = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_size_t()
    _ok(lib.tcm_get_stream(X, ctypes.byref(sp), ctypes.byref(sl)), 'get_stream')
    data = ctypes.string_at(sp, sl.value)
    open(args.out, 'wb').write(data)
    lib.tcm_close(X)
    print(f'[enc] {NFR} maps -> {len(data):,} bytes ({args.out}) in {time.time() - T0:.0f}s; '
          f'tokens sha {hashlib.sha256(np.ascontiguousarray(tok_all[:NFR]).tobytes()).hexdigest()[:16]}', flush=True)


# ---------------------------------------------------------------- 解码
def decode(args):
    data = open(args.stream, 'rb').read()
    maps = decode_stream(data, args.device, frames=args.frames, log_path=args.log, ref_path=args.ref)
    if args.out:
        maps.tofile(args.out)


def decode_stream(data, dev='cuda', frames=0, log_path=None, ref_path=None, verbose=True, progress=None):
    """E21 token 流 -> (n, 384, 512) uint8 类别图。inflate 用这个入口。
    progress(t, maps): 第 t 帧解完 (maps[t] 已写好) 后调用 —— inflate 用它让渲染与解码重叠。"""
    lib = load_lib()
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    X = lib.tcm_open(buf, len(data), 0, H, W, 1)
    if not X:
        raise SystemExit('tcm_open failed')
    NFR = lib.tcm_get_nmaps(X)
    if frames:
        NFR = min(NFR, frames)
    if progress is not None:
        NF.CAPTURE_MODE = 'thread_local'     # 渲染线程与录图并发: 只约束录图线程自己
    lo_p, hi_p = torch.cuda.Stream.priority_range() if dev.startswith('cuda') else (0, 0)
    s_inf = torch.cuda.Stream(priority=hi_p)
    s_tr = torch.cuda.Stream(priority=min(lo_p, hi_p + 1))   # 训练比逐行低一级; 最低一级留给并行的渲染
    tr = Traj(dev, NFR)
    m = tr.m
    ri = NR.RowInfer(m, stream=s_inf)
    ref = [json.loads(l) for l in open(ref_path)] if ref_path else None
    log = open(log_path, 'w') if log_path else None
    cbufs = [np.empty((H, W), np.uint8) for _ in range(5)]
    bits = np.empty((H, W), np.int16)
    mp = np.empty((H, W), np.uint8)
    maps = np.empty((NFR, H, W), np.uint8)
    q8f = np.empty((H, W, NCLS), np.int16)
    tok_pin = ri.tok_pin.numpy()
    q8_pin = ri.q8_pin.numpy()
    q8_ptr = _p(q8_pin, ctypes.c_int16)
    tok_ptr = _p(tok_pin)
    ev0 = torch.cuda.Event()
    ev_tr = torch.cuda.Event()
    T0 = time.time()
    tm = dict(begin=0.0, rows_gpu=0.0, rows_tcm=0.0, end=0.0, wait_train=0.0, launch=0.0)
    own = 0.0
    q8full_pin = torch.empty((H, W, NCLS), dtype=torch.int16, pin_memory=True)
    ev_end = torch.cuda.Event()
    ctx_ready = False
    for t in range(NFR):
        tt = time.time()
        if not ctx_ready:
            _ok(lib.tcm_get_context(X, *[_p(b) for b in cbufs]), f'get_context {t}')
        ctx_ready = False
        with torch.cuda.stream(s_inf):
            tr.put_cm(t, np.stack(cbufs[2:5]))
            tin = tr.frame_tin(t)
            wl = tr.snapshot()
            side = NR.side_model(m)           # 本帧整帧前向的 OBS 记在这里 (帧开始: 时间支路 / v_mix; 帧末: 竖直支路)
            ri.begin_frame(tin[None], wl, obs_side=side)
            ev0.record(s_inf)
        a = time.time()
        tm['begin'] += a - tt
        # 训练 (hi = t-1) 排进低优先级流; 等帧开始的权重快照算完再动主权重。
        # 一步一步地喂 (在途 <= INFLIGHT 步): 一次排满 20 步 (每步上千个核) 会把 GPU 提交队列塞满,
        # host 在 launch 里阻塞到训练快跑完, 逐行解码就和训练串行了 (T4 实测每帧 = 训练 + 解码)。
        s_tr.wait_event(ev0)
        plan = tr.plan(t)
        pend = []
        nxt = 0

        def pump(limit):
            nonlocal nxt
            while pend and pend[0].query():
                pend.pop(0)
            while nxt < len(plan) and len(pend) < limit:
                with torch.cuda.stream(s_tr):
                    tr.train_launch(*plan[nxt])
                    e_ = torch.cuda.Event()
                    e_.record(s_tr)
                pend.append(e_)
                nxt += 1
        pump(INFLIGHT)
        b = time.time()
        tm['launch'] += b - a
        g = c = 0.0
        for y in range(H):
            t1 = time.perf_counter()
            ri.run_row(y)
            if nxt < len(plan):
                pump(INFLIGHT)
            ri.wait()
            t2 = time.perf_counter()
            _ok(lib.tcm_set_nn_probs(X, q8_ptr), f'set_nn_probs {t} {y}')
            _ok(lib.tcm_decode_row(X), f'decode_row {t} {y}')
            _ok(lib.tcm_get_row(X, y, tok_ptr), f'get_row {t} {y}')
            q8f[y] = q8_pin
            mp[y] = tok_pin
            g += t2 - t1
            c += time.perf_counter() - t2
        tm['rows_gpu'] += g
        tm['rows_tcm'] += c
        _ok(lib.tcm_finish_map(X), f'finish_map {t}')
        _ok(lib.tcm_get_bits(X, _p(bits, ctypes.c_int16)), f'get_bits {t}')
        maps[t] = mp
        d = time.time()
        with torch.cuda.stream(s_inf):
            tr.put_frame(t, mp, bits)
            q8full = ri.vertical_obs_q8(side, tr.oh(tr.tok[t])[None], wl)
            q8full_pin.copy_(q8full, non_blocking=True)
            ev_end.record(s_inf)
        pump(len(plan) + 1)
        with torch.cuda.stream(s_tr):
            ev_tr.record(s_tr)
        # GPU 做帧末整帧前向 / 训练收尾的同时, CPU 做下一帧 TCM 的 map 开头 (运动补偿、cmap; 纯 CPU)
        if t + 1 < NFR:
            _ok(lib.tcm_get_context(X, *[_p(b) for b in cbufs]), f'get_context {t + 1}')
            ctx_ready = True
        ev_end.synchronize()
        with torch.cuda.stream(s_inf):
            side._flush_obs()
            ri.check_bad()
        if not np.array_equal(q8full_pin.numpy(), q8f):
            raise RuntimeError(f'frame {t}: 逐行 Q8 != 整帧 Q8 ({int((q8full_pin.numpy() != q8f).sum())} 个不同)')
        e = time.time()
        tm['end'] += e - d
        ev_tr.synchronize()
        f_ = time.time()
        tm['wait_train'] += f_ - e
        torch.cuda.current_stream().wait_stream(s_tr)
        torch.cuda.current_stream().wait_stream(s_inf)
        loss, nk = tr.frame_end(side.obs)
        show = verbose and (t % 25 == 0 or t == NFR - 1)
        # [Claude 12-07] 逐帧哈希 (参数拷回 CPU + 两次 sha256) 只在要写日志或对拍时算; inflate 两者都没有
        if log or ref is not None or show:
            cb = q8_bytes(q8f, mp)
            own += cb
        if log or ref is not None:
            rec = {'t': t, 'q8': hashlib.sha256(q8f.tobytes()).hexdigest()[:16], 'state': tr.state_hash(),
                   'cnn_B': round(cb, 2), 'tcm_bits_B': round(float(bits.astype(np.int64).sum()) / 128, 2),
                   'loss': round(loss, 5), 'nkchg': nk, 'step': m.step, 'sec': round(time.time() - tt, 3)}
            if log:
                log.write(json.dumps(rec) + '\n')
                log.flush()
            if ref is not None:
                r = ref[t]
                if r['q8'] != rec['q8'] or r['state'] != rec['state']:
                    raise RuntimeError(f'frame {t}: 与编码端失步 (q8 {rec["q8"]} vs {r["q8"]}, state {rec["state"]} vs {r["state"]})')
        if progress is not None:
            progress(t, maps)
        if show:
            el = time.time() - T0
            print(f"[dec] {t:4d} cnn {cb:7.1f} B loss {loss:.3f} nk {nk} | {el:6.0f}s  "
                  + ' '.join(f'{k} {v:.0f}' for k, v in tm.items()), flush=True)
    lib.tcm_close(X)
    el = time.time() - T0
    sha = hashlib.sha256(maps.tobytes()).hexdigest()
    print(f'[dec] {NFR} maps in {el:.0f}s ({el / NFR:.3f} s/frame); tokens sha {sha[:16]}; '
          + ' '.join(f'{k} {v:.1f}' for k, v in tm.items()), flush=True)
    print(json.dumps({'frames': NFR, 'sec': round(el, 1), 'sha': sha, **{k: round(v, 1) for k, v in tm.items()}}))
    if log:
        log.close()
    return maps


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('encode')
    e.add_argument('--frames', type=int, default=600)
    e.add_argument('--out', required=True)
    e.add_argument('--log')
    e.add_argument('--device', default='cuda')
    e.add_argument('--params', default='~/cc_fusion/tcm/encoder_params.txt')
    e.add_argument('--tokens', help='token 图: .npy 或原始 uint8 (N, 384, 512); 默认 research/out/e8_tokens157.npy')
    d = sp.add_parser('decode')
    d.add_argument('stream')
    d.add_argument('--out')
    d.add_argument('--log')
    d.add_argument('--ref', help='编码端日志: 逐帧比对 Q8 / 状态哈希, 失步立刻报错')
    d.add_argument('--frames', type=int, default=0)
    d.add_argument('--device', default='cuda')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (encode if a.cmd == 'encode' else decode)(a)


if __name__ == '__main__':
    main()
