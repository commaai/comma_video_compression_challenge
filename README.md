<div align="center">
<h1>comma video compression challenge</h1>

<h3>
  <a href="https://comma.ai/leaderboard">Leaderboard</a>
  <span> · </span>
  <a href="https://comma.ai/jobs">comma.ai/jobs</a>
  <span> · </span>
  <a href="https://discord.comma.ai">Discord</a>
  <span> · </span>
  <a href="https://x.com/comma_ai">X</a>
</h3>

</div>

 `./videos/0.mkv` is a 1 minute 37.5 MB dashcam video. Make it as small as possible while preserving semantic content and temporal dynamics.

- semantic content distortion is measured using:
  - a SegNet: average class disagreements between the predictions of a SegNet evaluated on original vs. reconstructed frames
- temporal dynamics distortion is measured using:
  - a PoseNet: MSE of the outputs of a PoseNet evaluated on original vs. reconstructed 2 consecutive frames
- the compression rate is:
  - the size of the compressed archive divided by the size of the original archive
- the final score is computed as (lower is better):
  - score = 100 * segnet_distortion + 25 * rate + √ (10 * posenet_distortion)

<p align="center">
<img height="800" alt="image" src="https://github.com/user-attachments/assets/eac1bf44-3b35-40fd-ab82-4dde4a2f5d07" />
</p>

## coding agents and LLMs policy
If you're attempting this challenge, you are probably doing it for fun or for applying for a job at comma, hopefully both. If you're not writing and reading most of the code you are submitting, then what's the point?!
This policy is mostly inspired by [rust's LLMs usage policy](https://forge.rust-lang.org/policies/llm-usage.html)
Any violation of this policy will result in a closed PR, repeated violations will result in a ban.

**allowed uses**
- write, refine, check, suggest, review parts of the code
- document, organize, answer questions, analyze information for personal and internal use

**banned uses**
- write all of the code
- write full PR description and public facing comments


## prize pool - ~~submit by May, 3rd 2026 11:59pm AOE~~
The challenge is still open for submissions! Submit to get on the leaderboard, apply for a job/internship, or just for fun! See [submission format and rules](#submission-format-and-rules)

Congratulations to the competition winners! See leaderboard for more submissions.

- 1st place: [comma four OR $1,000] + special swag: [@SajayR](https://github.com/SajayR) ([#101](https://github.com/commaai/comma_video_compression_challenge/pull/101))
- 2nd place: $500 + special swag: [@rem2](https://github.com/rem2) ([#103](https://github.com/commaai/comma_video_compression_challenge/pull/103))
- 3rd place: $250 + special swag: [@EthanYangTW](https://github.com/EthanYangTW) ([#102](https://github.com/commaai/comma_video_compression_challenge/pull/102))
- Best write-up (visualizations, patterns, etc.): [comma four OR $1,000] + special swag: [@AaronLeslie138](https://github.com/AaronLeslie138) ([write-up](https://aaronleslie.dev/blog/comma-compression))
- Honorary prize (open-code, new approach): $500 + special swag: [@Quantizr](https://github.com/Quantizr) ([#55](https://github.com/commaai/comma_video_compression_challenge/pull/55))
- Honorary prize (open-code, new approach): $500 + special swag: [@AaronLeslie138](https://github.com/AaronLeslie138) ([#95](https://github.com/commaai/comma_video_compression_challenge/pull/95))
- Honorary prize (open-code, new approach): $500 + special swag: [@valtterivalo](https://github.com/valtterivalo) ([#105](https://github.com/commaai/comma_video_compression_challenge/pull/105))


## quickstart
Clone the repo
```
git clone https://github.com/commaai/comma_video_compression_challenge.git && cd comma_video_compression_challenge
```

Install dependencies
```
sudo apt-get update && sudo apt-get install -y git-lfs ffmpeg zip unzip  # Linux
brew install git-lfs ffmpeg                                    # (or) macOS (with Homebrew)
git lfs install && git lfs pull
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --group cpu                                            # cpu|cu126|cu128|cu130|mps
source .venv/bin/activate
```

Test Dataloaders and Models
```
python frame_utils.py
python modules.py
```

Create a submission dir and copy the fast baseline_fast scripts
```
mkdir -p submissions/my_submission
cp submissions/baseline_fast/{compress.sh,inflate.{sh,py}} submissions/my_submission/
```

Compress
```
bash submissions/my_submission/compress.sh
```

Evaluate
```
bash evaluate.sh --submission-dir ./submissions/my_submission --device cpu  # cpu|cuda|mps
```

If everything worked as expected, this should produce a `report.txt` file with this content:
```
=== Evaluation config ===
  batch_size: 16
  device: cpu
  num_threads: 2
  prefetch_queue_depth: 4
  report: submissions/baseline_fast/report.txt
  seed: 1234
  submission_dir: submissions/baseline_fast
  uncompressed_dir: /home/batman/comma_video_compression_challenge/videos
  video_names_file: /home/batman/comma_video_compression_challenge/public_test_video_names.txt
=== Evaluation results over 600 samples ===
  Average PoseNet Distortion: 0.38042614
  Average SegNet Distortion: 0.00946623
  Submission file size: 2,244,900 bytes
  Original uncompressed size: 37,545,489 bytes
  Compression Rate: 0.05979147
  Final score: 100*segnet_dist + √(10*posenet_dist) + 25*rate = 4.39
```

## submission format and rules

A submission is a Pull Request to this repo that includes:

- **a download link to `archive.zip`** — your compressed data.
- **`inflate.sh`** — a bash script that converts the extracted `archive/` into raw video frames.
- **optional**: a compression script that produces `archive.zip` from the original videos, and any other assets you want to include (code, models, etc.)

See [submissions/baseline_fast/](submissions/baseline_fast/) for a working example, and  `./evaluate.sh` for how the evaluation process works.

Open a Pull Request with your submission and follow the template instructions to be evaluated.

### evaluation

```bash
bash evaluate.sh --submission-dir ./submissions/baseline_fast --device cpu|cuda|mps
```

The official evaluation has a time limit of 30 minutes. Pick your runtime: github's "linux-nvidia-t4" GPU instance (RAM: 26GB, VRAM: 16GB) or github's "ubuntu-latest" CPU instance (CPU: 4, RAM: 16GB).

### rules

- External libraries and tools can be used and won't count towards compressed size, unless they use large artifacts (neural networks, meshes, point clouds, etc.), in which case those artifacts should be included in the archive and will count towards the compressed size. This applies to the PoseNet and SegNet.
- You can use anything for compression, including the models, original uncompressed video, and any other assets you want to include.
- Submissions are done via public Pull Requests. You may include your compression script in the submission, but it's not required.
- Final ranking will be based on the public leaderboard, no private testing will be performed.

## leaderboard (lower is better)

<!-- TABLE-START -->
<table class="ranked">
 <thead>
  <tr>
   <th>
   </th>
   <th>
    score
   </th>
   <th>
    name
   </th>
   <th>
    link
   </th>
  </tr>
 </thead>
 <tbody>
  <tr>
   <td>
   </td>
   <td>
    0.088
   </td>
   <td>
    tcm_online_nn
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/158" target="_blank">
     #158
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.103
   </td>
   <td>
    darskkaa_dz
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/157" target="_blank">
     #157
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.103
   </td>
   <td>
    darskkaa_dz
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/157" target="_blank">
     #157
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.109
   </td>
   <td>
    tcm_ctxmix
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/156" target="_blank">
     #156
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.125
   </td>
   <td>
    hypery11_carrier_joint
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/153" target="_blank">
     #153
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.125
   </td>
   <td>
    size_matters
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/152" target="_blank">
     #152
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.126
   </td>
   <td>
    darskkaa_rdo
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/151" target="_blank">
     #151
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.134
   </td>
   <td>
    semantic_folded
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/150" target="_blank">
     #150
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.136
   </td>
   <td>
    adaptive_renderer_codec
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/149" target="_blank">
     #149
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.136
   </td>
   <td>
    joint_hops
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/146" target="_blank">
     #146
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.148
   </td>
   <td>
    semantic_blocks
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/141" target="_blank">
     #141
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.148
   </td>
   <td>
    semantic_joint_ctxmix
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/140" target="_blank">
     #140
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.158
   </td>
   <td>
    warped-context-hpac
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/145" target="_blank">
     #145
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.161
   </td>
   <td>
    editable_semantic_tokens
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/143" target="_blank">
     #143
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.162
   </td>
   <td>
    hpac_rowpack
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/148" target="_blank">
     #148
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.162
   </td>
   <td>
    semantic-pose-HPAC_CPR1_polished
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/135" target="_blank">
     #135
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.166
   </td>
   <td>
    cpr1_cbq_matched8
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/133" target="_blank">
     #133
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.168
   </td>
   <td>
    judge_map_codec
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/155" target="_blank">
     #155
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.172
   </td>
   <td>
    semantic-pose-HPAC_CPR1
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/130" target="_blank">
     #130
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.187
   </td>
   <td>
    rhnerv_latent_polish
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/128" target="_blank">
     #128
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.190
   </td>
   <td>
    qlp_exactgrid
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/129" target="_blank">
     #129
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.191
   </td>
   <td>
    qlp_exactgrid
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/127" target="_blank">
     #127
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.191
   </td>
   <td>
    hnerv_qlp
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/125" target="_blank">
     #125
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.191
   </td>
   <td>
    rhnerv_comma
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/112" target="_blank">
     #112
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.192
   </td>
   <td>
    hnerv_fec6_fixed_huffman_k16
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/110" target="_blank">
     #110
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.193
   </td>
   <td>
    hnerv_ft_microcodec 👑
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/101" target="_blank">
     #101
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.195
   </td>
   <td>
    hnerv_lc_ac 👑
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/103" target="_blank">
     #103
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.195
   </td>
   <td>
    hnerv_lc_v2_scale095_rplus1 👑
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/102" target="_blank">
     #102
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.195
   </td>
   <td>
    hnerv_lc_v2 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/100" target="_blank">
     #100
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.197
   </td>
   <td>
    hnerv_muon_finetuned_from_pr95
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/98" target="_blank">
     #98
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.198
   </td>
   <td>
    kitchen_sink
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/105" target="_blank">
     #105
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.199
   </td>
   <td>
    hnerv_muon 💡 📖
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/95" target="_blank">
     #95
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.206
   </td>
   <td>
    rem2_HNeRV
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/96" target="_blank">
     #96
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.209
   </td>
   <td>
    belt_and_suspenders
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/106" target="_blank">
     #106
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.229
   </td>
   <td>
    vibe_coder_final_boss
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/97" target="_blank">
     #97
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.229
   </td>
   <td>
    apogee
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/107" target="_blank">
     #107
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.231
   </td>
   <td>
    qhnerv_ft_best
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/104" target="_blank">
     #104
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.249
   </td>
   <td>
    hpac_coder_hybrid
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/91" target="_blank">
     #91
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.258
   </td>
   <td>
    adaptive_masking_joint_frame_model
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/85" target="_blank">
     #85
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.260
   </td>
   <td>
    qzs3_range_joint_r258
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/92" target="_blank">
     #92
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.274
   </td>
   <td>
    jas0xf_adversarial_neural_representation 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/86" target="_blank">
     #86
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.275
   </td>
   <td>
    adaptive_range_mask
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/84" target="_blank">
     #84
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.280
   </td>
   <td>
    qrepro 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/90" target="_blank">
     #90
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.288
   </td>
   <td>
    qzs3_range_mask 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/81" target="_blank">
     #81
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.315
   </td>
   <td>
    qpose14_r55_segactions_minp
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/79" target="_blank">
     #79
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.315
   </td>
   <td>
    qzs3_tile_delta_r147
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/77" target="_blank">
     #77
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.316
   </td>
   <td>
    qpose14_qzs3_filmq9g_slsb1_r55
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/67" target="_blank">
     #67
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.320
   </td>
   <td>
    henosis_qz_n3z_r25_clean
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/65" target="_blank">
     #65
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.321
   </td>
   <td>
    flatpup
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/93" target="_blank">
     #93
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.325
   </td>
   <td>
    qpose14
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/63" target="_blank">
     #63
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.331
   </td>
   <td>
    unified_brotli
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/64" target="_blank">
     #64
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.333
   </td>
   <td>
    quantizr 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/55" target="_blank">
     #55
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.344
   </td>
   <td>
    qpose14_poseq6
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/76" target="_blank">
     #76
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.368
   </td>
   <td>
    ph4ntom_drv
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/74" target="_blank">
     #74
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.375
   </td>
   <td>
    fp4_mask_gen
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/62" target="_blank">
     #62
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.382
   </td>
   <td>
    selfcomp
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/56" target="_blank">
     #56
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.481
   </td>
   <td>
    roro_perframe_hnerv
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/119" target="_blank">
     #119
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.602
   </td>
   <td>
    mask2mask 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/53" target="_blank">
     #53
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    0.717
   </td>
   <td>
    tomasdousek
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/71" target="_blank">
     #71
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.236
   </td>
   <td>
    codex_metric_yshift_av1 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/60" target="_blank">
     #60
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.891
   </td>
   <td>
    neural_inflate 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/49" target="_blank">
     #49
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.914
   </td>
   <td>
    svtav1_dilated_ren
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/58" target="_blank">
     #58
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.944
   </td>
   <td>
    roi_v2
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/48" target="_blank">
     #48
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.947
   </td>
   <td>
    av1_roi_lanczos_unsharp
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/31" target="_blank">
     #31
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.979
   </td>
   <td>
    svtav1_av1grain_10bit
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/51" target="_blank">
     #51
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    1.981
   </td>
   <td>
    damir_bearclaw_002 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/30" target="_blank">
     #30
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.005
   </td>
   <td>
    roi_gop300_c34
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/43" target="_blank">
     #43
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.020
   </td>
   <td>
    v4_qp_aq2_roi 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/44" target="_blank">
     #44
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.033
   </td>
   <td>
    av1_crf31_bicubic
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/52" target="_blank">
     #52
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.052
   </td>
   <td>
    svtav1_cheetah
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/24" target="_blank">
     #24
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.070
   </td>
   <td>
    svtav1_45pct_unsharp20_direct
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/27" target="_blank">
     #27
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.083
   </td>
   <td>
    svtav1_gop360_binomial_unsharp
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/26" target="_blank">
     #26
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.083
   </td>
   <td>
    av1_sharp1_adaptive
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/23" target="_blank">
     #23
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.086
   </td>
   <td>
    svtav1_45pct_unsharp 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/20" target="_blank">
     #20
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.158
   </td>
   <td>
    svtav1_spline_fg22
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/37" target="_blank">
     #37
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.200
   </td>
   <td>
    svt_av1_lanczos_fg
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/18" target="_blank">
     #18
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    2.553
   </td>
   <td>
    h265_g16_512x384_veryslow
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/21" target="_blank">
     #21
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    3.323
   </td>
   <td>
    optimized
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/22" target="_blank">
     #22
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    3.833
   </td>
   <td>
    delta_codec 💡
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/61" target="_blank">
     #61
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    4.390
   </td>
   <td>
    baseline_fast
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/tree/3e91fd50585789e50a636479ae80f4f877c5e2ac/submissions/baseline_fast" target="_blank">
     #1
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    5.086
   </td>
   <td>
    damir_bearclaw_003
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/pull/39" target="_blank">
     #39
    </a>
   </td>
  </tr>
  <tr>
   <td>
   </td>
   <td>
    25.000
   </td>
   <td>
    no_compress
   </td>
   <td>
    <a href="https://github.com/commaai/comma_video_compression_challenge/tree/3e91fd50585789e50a636479ae80f4f877c5e2ac/submissions/no_compress" target="_blank">
     #0
    </a>
   </td>
  </tr>
 </tbody>
</table>
<!-- TABLE-END -->

> mirrored from [comma.ai/leaderboard](https://comma.ai/leaderboard)

## going further

Check out this large grid search over various ffmpeg parameters. Each point in the figure corresponds to a ffmpeg setting. The fastest encoder setting was submitted as the baseline_fast. You can inspect the grid search [here](https://github.com/user-attachments/files/26169452/grid_search_results.csv) and look for patterns.

<p align="center">
<img width="500" height="500" alt="image" src="https://github.com/user-attachments/assets/ee097dbd-9912-4e7f-a24c-834c178d9668"/>
</p>

You can also use [test_videos.zip](https://huggingface.co/datasets/commaai/comma2k19/resolve/main/compression_challenge/test_videos.zip), which is a 2.4 GB archive of 64 driving videos from the comma2k19 dataset, to test your compression strategy on more samples.

The evaluation script and the dataloader are designed to be scalable and can handle different batch sizes, sequence lengths, and video resolutions. You can modify them to fit your needs.

## community write-ups and forks

- [How I (Spiritually) Won comma.ai's Compression Challenge](https://aaronleslie.dev/blog/comma-compression) by [@AaronLeslie138](https://github.com/AaronLeslie138)
- [Generator Visualizations](https://tomdousek.github.io/) by [@TomDousek](https://github.com/TomDousek)
- [VIBE_CODER_FINAL_BOSS - comma video compression challenge writeup](https://comma-writeup.pages.dev/) by [@BradyMeighan](https://github.com/BradyMeighan)
- [kitchen sink - comma compression writeup](https://github.com/user-attachments/files/27357161/kitchen-sink.html) by [@valtterivalo](https://github.com/valtterivalo)
- [Compressing What the Evaluator Can See](https://github.com/SajayR/comma_video_compression_challenge/blob/cce857392701e73861ad513d34906faba523f719/submissions/qrepro/README.md) by [@SajayR](https://github.com/SajayR)
- [comma.ai Video Compression Challenge](https://areyanr.github.io/Portfolio/comma/) by [@AreyanR](https://github.com/AreyanR)
- [Beyond 0.1: Training a neural network while it decodes](https://wzqvip.github.io/posts/beyond-0.1/) by [@wzqvip](https://github.com/wzqvip)
