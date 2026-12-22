# X-Dance video control with the VBench-I2V subject judge

Download the 12 driving videos and their captions from the pinned X-Dance dataset. The 15 samples use each video's opening segment and a second segment starting at 2 seconds from the first three videos. Each reference image is the first decoded frame of its control clip. The dataset card calls the material a test set and its Hub viewer labels the split train. Overlap with model training is unknown. [X-Dance release](https://huggingface.co/datasets/MCG-NJU/X-Dance/tree/da23eb05841d22367d69505bc8deb42a9e9f181f) · [Frozen sample selection](fixtures.json)

```sh
python3 evaluation/xdance_video_control/evaluate.py --model wan22_fun_a14b_control_q6_k
```

The CU117 image prepares the inputs with FFmpeg 4.4.2 and x264 core 163. Each segment is scaled with preserved aspect ratio, padded to 480 × 832 and encoded as 33 frames at 16 fps and CRF 17. The runner checks the control MP4 and reference PNG against the recorded digests. The CU124 model then generates one video per caption, reference and driving clip, using seeds 42 through 56.

The VBench-I2V subject judge compares normalized DINO ViT-B/16 features for the reference and generated frames. It combines the maximum reference-to-frame similarity with the mean and minimum consecutive-frame similarities using weights 0.4, 0.3 and 0.3. The arithmetic mean over 15 clips is written to `scores.json` under `vbench_i2v_subject_dino_15_video_control_proxy`. This appearance and temporal-consistency proxy leaves control-motion accuracy unmeasured. [VBench-I2V evaluator](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_i2v/i2v_subject.py) · [DINO weights](https://huggingface.co/dc-ai/vbench_pretrained_models/blob/d6ddad44430e861088ae49409dac073d04dc7e12/dino_model/dino_vitbase16_pretrain.pth)

## MetaX C500

Set `MUXI_RENDER_DEVICE` and follow the
[C500 model instructions](../../tianyi/platforms/MUXI_C500/wan22_fun_a14b_control_q6_k/).

```bash
python3 -m evaluation.xdance_video_control.evaluate_MUXIC500 --model wan22_fun_a14b_control_q6_k
```

The evaluator uses the same 15 driving clips, first-frame reference images,
captions and seeds. The CPU DINO subject score was **0.95075** on C500 and
**0.94971** on A100. The default output directory
is `outputs/wan22_fun_a14b_control_q6_k/xdance-muxic500/`. Add `--score-only`
to rescore the 15 videos using their saved requests and reference images.
