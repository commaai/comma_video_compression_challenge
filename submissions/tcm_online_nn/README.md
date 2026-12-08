# tcm_online_nn

Decode-time learning of a zero-weight integer CNN that helps the TCM coder compress the semantic
token maps. archive.zip (113,426 B) = 9 B header + 12,141 B renderer + 4,248 B carrier +
96,928 B token stream. The CNN (55,061 parameters) is trained *during* inflation from a fixed
seed, so nothing is stored; all arithmetic is integer so the encoder and the T4 decoder are
bit-identical.

## inflate

    bash inflate.sh <archive_dir|archive.zip|payload> <out_dir> [video_names]

Requires `cc`, Python 3 with numpy+torch, and a CUDA GPU (same as #157). Produces
`<out_dir>/0.raw` (1200 x 874 x 1164 x 3, headerless uint8 RGB). The frames are byte-identical
to #157's (sha256 23a78272...) because only the token stream coder changed.

## compress (optional)

    bash compress.sh <f1_fusion_archive.zip> <out_archive.zip>

Needs a GPU; the token stream is produced by the same online-training trajectory.

## expected score

0.0883 on the official linux-nvidia-t4 evaluation (vs 0.1033 for #157); SegNet/PoseNet
distortions are #157's, the rate term drops by 22,550 B.

## evaluation (Colab T4 replica, not the official runner)

Measured three times on fresh Colab T4 runtimes (16 GB VRAM, 2 vCPU, torch 2.9.0+cu128,
DALI 1.52.0, official repo @05558bd) with a replica of `eval.yml`. The third run used
**this submission directory itself**: 21 tracked files + archive.zip, compile cache cleared
(frame 0 = 49 s).

| run | what | score | inflate |
|---|---|---|---|
| 1 | first code | 0.0883 | E21 unit 18:07 |
| 2 | current code + cold-start fix | 0.0883 | 17:35 |
| 3 | **this directory**, cold | **0.0883** | `inflate.sh` 16:35.7 (decode 986.4 s) + scoring 35 s = `evaluate.sh` 1,054 s |

| | |
|---|---|
| Average SegNet Distortion | 0.00011876 |
| Average PoseNet Distortion | 0.00000008 |
| archive | 113,426 B |
| Compression Rate | 0.00302103 |
| **score** | **0.0883** — Colab T4 replica (#157 = 0.1033) |

Whole job ~20.5 min (env ~2.5 min + `evaluate.sh` 1,054 s) against the 30 min limit, i.e.
~9.5 min margin. All three runs give the same `0.raw` sha256 (`e9da9807...`), which is also
what the #157 render path produces on the same T4, so the SegNet/PoseNet terms are identical
to #157 and the entire gain is in the rate term (135,976 B -> 113,426 B).
