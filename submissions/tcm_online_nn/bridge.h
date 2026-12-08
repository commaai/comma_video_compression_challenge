/* E21: TCM (C) <-> CNN driver (Python/GPU) 行级接口契约。
 *
 * 实现方: taco, 在 tcm.c 的 NNDEEP 构建里实现这些导出(tcm_open/tcm_decode_row/...),
 * 并编译成 libtcm.so 供 driver.py 用 ctypes 调用。
 * 目标: CPU 上 TCM 逐行解码; 每解完一行, 由 GPU 给出下一行的 5 类 log2 概率(int16 Q8)。
 * 约束: 所有数值运算必须是整数/定点; 该接口本身不引入任何浮点数学。
 */
#ifndef E21_BRIDGE_H
#define E21_BRIDGE_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tcm_ctx tcm_ctx;

enum { TCM_OK = 0, TCM_EOF = 1, TCM_ERR = -1 };

/* nmaps=600, H=384, W=512; nn_on = archive 头里的 flag 位 */
tcm_ctx *tcm_open(const uint8_t *stream, size_t len, int nmaps, int H, int W, int nn_on);
void     tcm_close(tcm_ctx *c);

/* 解码"当前 map 的下一行"(用上一次 tcm_set_nn_probs 传入的概率; 第一行之前先传第 0 行)。 */
int tcm_decode_row(tcm_ctx *c);

/* 下一行的 NN 概率: probs[W][5], int16 Q8 = round(log2(p) * 256), 行优先。 */
int tcm_set_nn_probs(tcm_ctx *c, const int16_t *probs);

/* 当前 map 的上下文(供 CNN 输入): 各自 H*W 的类别图, 由 TCM 解码端自己算(不许用 e3 MC)。
 * 取值: 0..4 = 类别; cmap/cmap2/cmap3 里 5 = 投影越界(OOB), CNN 输入里编成全零 one-hot。
 * 第 0 帧没有 t-1/t-2/cmap, 第 1 帧没有 t-2: 这些通道整张置零 (研究版 temporal_in 的 g(k) 门控)。
 * [Claude 12-05: 补充取值约定, 与 scripts/e21d_focus.py 的 temporal_in 一致] */
int tcm_get_context(tcm_ctx *c, uint8_t *t1, uint8_t *t2, uint8_t *cmap,
                    uint8_t *cmap2, uint8_t *cmap3);

/* 当前 map 已解出的行(< next_row 的行有效)。 */
int tcm_get_map(tcm_ctx *c, uint8_t *out);

/* 刚解出的第 y 行 (W 个 token), 送进 CNN 竖直支路的逐行缓存。比每行拷整张 map 便宜。 [Claude 12-05 新增] */
int tcm_get_row(tcm_ctx *c, int y, uint8_t *out);

/* 上一张 map 解完后, 每个像素的实际 TCM 码长(bits, Q4 int16), 用于训练加权。 */
int tcm_get_bits(tcm_ctx *c, int16_t *out);

/* 一张 map 解完后调用: 结束算术状态、校验尾部。 */
int tcm_finish_map(tcm_ctx *c);

/* ---- 编码端(compress 脚本用) ---- */
/* 编码当前 map 的下一行(输入是真实类别行, 供 teacher forcing); 训练轨迹必须与解码端一致。 */
int tcm_encode_row(tcm_ctx *c, const uint8_t *row_classes);   /* row_classes[W], 0..4 */
/* [Claude 12-05 建议] 编码端按帧即可: 整张 map + 整帧 NN 概率 (H*W*5 int16 Q8, 与研究版 TCM_NN 格式相同)。
 * 先实现这个 (研究版 tcm_nn 已经是整帧读入), 解码端的逐行接口第二步再做。 */
int tcm_encode_map(tcm_ctx *c, const uint8_t *map, const int16_t *probs_frame);
int tcm_get_stream(tcm_ctx *c, const uint8_t **out, size_t *len);

/* ---- tcm.c 内部 hook (非导出, 给实现者参考) ----
 * #define NNDEEP 1
 * nin = na + 1 + 1;
 * in[na + 1] = nn_node_stretch(y, x, node, c1, c2, others);   // 整数 stretch 表, 复用 TCM 现有表
 * // 初始权重 w0, 与其他输入相同; 不要在末端再加混合级
 * // archive 头: 1 bit NN flag, 保持旧流可解
 */

#ifdef __cplusplus
}
#endif
#endif /* E21_BRIDGE_H */
