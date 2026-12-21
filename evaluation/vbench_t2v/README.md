# VBench text-to-video evaluation

From the repository root, run the complete evaluation with a model directory name.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_disney_3000
```

The launcher generates one video for each of the 15 frozen prompts, with seeds 42 through 56. Each video contributes to the dimensions listed in its original `VBench_full_info.json` annotation. The official VBench 0.1.5 judges receive the English prompt and its auxiliary object, scene, color or style labels. The exported score is the unweighted mean of 16 dimension scores. All 15 videos must decode in full. Outputs are written under `outputs/<model>/vbench-t2v15/`, including per-dimension official results and `vbench_metrics.json`. [VBench](https://github.com/Vchitect/VBench) · [Frozen prompts](fixtures.json)

The judges run in the shared `a100-cu117-vbench` image and retrieve the frozen public judge weights on first use. The text-to-video dimensions also use GRIT with Detectron2 v0.6, UMT, Tag2Text, ViCLIP and BERT. The color metric follows the recorded zero-detection rule: if the official implementation finds no target object in any selected clip, the dimension score is zero by default. EchoShot keeps that score undefined and averages the defined dimensions. [VBench checkpoints](https://huggingface.co/dc-ai/vbench_pretrained_models/tree/d6ddad44430e861088ae49409dac073d04dc7e12) · [BERT checkpoint](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)

MobileWan uses the archived [50-prompt subset](fixtures50.json), with seeds 42 through 91. Its outputs are written under `outputs/mobilewan/vbench-t2v50/`.

## MetaX C500

[Bernini-R 1.3B](../../tianyi/platforms/MUXI_C500/bernini_r_1_3b/README.md)
generates 33 frames at 832 × 480 and 16 fps for each of the 15 prompts.
The CPU judges score all 16 dimensions and process background features
one frame at a time. For the same scoring setup on A100, set
`"vbench_score_device": "cpu"` and `"vbench_background_frame_batch": 1`
in its [configuration](../../tianyi/models/bernini_r_1_3b/config.json).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_1_3b
```

[Bernini-R GGUF Q4_K_M](../../tianyi/platforms/MUXI_C500/bernini_r_gguf_q4_k_m/README.md)
generates 33 frames per clip. The CPU scorer uses the same 15 prompts,
seeds and 16 dimensions as the A100 evaluation.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_gguf_q4_k_m
```

[Bernini-R LightX2V 4-step](../../tianyi/platforms/MUXI_C500/bernini_r_lightx2v_4step/README.md)
generates 49 frames per prompt. The CPU scorer uses the same 15 prompts,
seeds and 16 dimensions as the A100 evaluation.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_lightx2v_4step
```

With the shared C500 image and an allocated render node, run the native ModelScope model on the same 15 prompts. Inference and VBench scoring use the allocated card in sequence.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model modelscope_damo_t2v_native
```

The metrics and videos are written under `outputs/modelscope_damo_t2v_native/vbench-t2v15-muxic500/`. Pass `--score-only` to evaluate videos already present in the output directory.

Run [Zeroscope v2 576w on C500](../../tianyi/platforms/MUXI_C500/zeroscope_v2_576w/README.md)
on the same 15 prompts with 24 frames per clip.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model zeroscope_v2_576w
```

[VideoCrafter2](../../tianyi/platforms/MUXI_C500/videocrafter2/README.md)
generates 16 frames at 10 fps for each of the 15 prompts with seeds 42–56.
The CPU scorer averages 16 dimensions and encodes background features one
frame at a time. To repeat the same scoring on A100, temporarily set
`"vbench_score_device": "cpu"` and `"vbench_background_frame_batch": 1`
in the [A100 configuration](../../tianyi/models/videocrafter2/config.json).
With CPU scoring, the mean was 0.692617 on A100 and 0.684362 on C500.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model videocrafter2
```

[ContentV-8B](../../tianyi/platforms/MUXI_C500/contentv_8b/README.md)
generates 49 frames per prompt at 24 fps. C500 scores the 15 clips on CPU
across 16 VBench dimensions, encoding background features one frame at a time.
For the same scoring on A100, temporarily set `"vbench_score_device": "cpu"`
and `"vbench_background_frame_batch": 1` in the
[A100 configuration](../../tianyi/models/contentv_8b/config.json).

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model contentv_8b
```

[Motion Consistency Model](../../tianyi/platforms/MUXI_C500/motion_consistency_model/README.md)
uses the same 15 prompts and CPU seeds as A100. Each clip has 16 frames
at 7 fps. To run the same 16 VBench judges on CPU for both platforms, set
`"vbench_score_device": "cpu"` in the
[A100 configuration](../../tianyi/models/motion_consistency_model/config.json)
for the comparison.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model motion_consistency_model
```

[HunyuanVideo 1.5 Rapid AIO](../../tianyi/platforms/MUXI_C500/hunyuan_video15_rapid_aio/README.md)
generates 121 frames per prompt at 16 fps. C500 scores all 15 clips on CPU,
extracting background features one frame at a time. To compare both platforms
with the same scorer settings, temporarily set `"vbench_score_device": "cpu"`
and `"vbench_background_frame_batch": 1` in the
[A100 configuration](../../tianyi/models/hunyuan_video15_rapid_aio/config.json).

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video15_rapid_aio
```

[Animov 0.1.1](../../tianyi/platforms/MUXI_C500/animov_0_1_1/) generates one
eight-frame clip per prompt at 256 × 256 and 8 fps. Both platforms use
FP16, 15 DDIM steps, guidance 7.5 and seeds 42 through 56. The mean over
16 dimensions was **0.644666** on A100 and **0.641141** on C500.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animov_0_1_1
```

[Animov 512x](../../tianyi/platforms/MUXI_C500/animov_512x/README.md)
uses the [15 prompts](fixtures.json) with seeds 42–56. Each H.264 clip
contains eight 256 × 256 frames at 8 fps. VBench reports the mean across
16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animov_512x
```

[VDO Animov 512x](../../tianyi/platforms/MUXI_C500/vdo_animov_512x/README.md)
generates eight frames at 8 fps for each of the 15 original prompts.
C500 scores all 16 dimensions on CPU and encodes background features
one frame at a time. To rescore on A100 with the same settings, temporarily
set `"vbench_score_device": "cpu"` and `"vbench_background_frame_batch": 1`
in the [A100 configuration](../../tianyi/models/vdo_animov_512x/config.json).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vdo_animov_512x
```

Wan2.1 T2V 1.3B uses the 15 expanded prompts recorded by the A100 run. The VBench judges use the original prompts and check all 81 frames per clip. [Expanded prompts](wan21_expanded_prompts.json)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_1_3b
```

Wan2.1 Native T2V 1.3B generates 81 frames from each of the original 15 VBench prompts. Scoring uses the CPU path from its C500 acceptance run.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_native_t2v_1_3b
```

[Wan2.1 LongCat step 1000](../../tianyi/platforms/MUXI_C500/wan21_longcat_step1000/README.md)
generates 81 frames at 16 fps for each of the 15 original prompts.
We rescored both sets of videos on CPU, encoding background features
one frame at a time. C500 uses these settings by default. To reproduce
the A100 score, set `"vbench_score_device": "cpu"` and
`"vbench_background_frame_batch": 1` in the [A100 configuration](../../tianyi/models/wan21_longcat_step1000/config.json).
The 16-dimension mean was **0.684385** on C500 and **0.684438** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_longcat_step1000
```

Wan2.1 LongCat [step 500](../../tianyi/platforms/MUXI_C500/wan21_longcat_step500/README.md)
and [step 1500](../../tianyi/platforms/MUXI_C500/wan21_longcat_step1500/README.md)
use 50 steps to generate 81 frames at 16 fps for each of the 15 original
prompts. Both platforms score the 16 VBench dimensions on CPU with one
background frame per batch.

| LongCat checkpoint | A100 mean | C500 mean |
| --- | ---: | ---: |
| [Step 500](../../tianyi/models/wan21_longcat_step500/config.json) | 0.687577 | 0.687551 |
| [Step 1500](../../tianyi/models/wan21_longcat_step1500/config.json) | 0.687014 | 0.685931 |

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_longcat_step500
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_longcat_step1500
```

To reproduce these runs on A100, edit the corresponding configuration linked
in the table. The original defaults generate 17 frames. Set `fps` to 16,
`sampling.num_frames` to 81 and `sampling.num_inference_steps` to 50.
Set `vbench_score_device` to `"cpu"` and `vbench_background_frame_batch` to 1
at the top level.

Wan14B T2V FusioniX FP16 generates 81 frames at 16 fps for each of the 15 prompts.
CPU scoring covers the same 16 VBench dimensions as A100.
[FusioniX inference](../../tianyi/platforms/MUXI_C500/wan14b_t2v_fusionix_fp16/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan14b_t2v_fusionix_fp16
```

LTX-2 19B generates 121 frames per prompt at 768 × 512 and 24 fps.
The CPU scorer checks all 15 clips and reports the mean of 16 VBench dimensions.
[LTX-2 inference](../../tianyi/platforms/MUXI_C500/ltx_2_19b/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_2_19b
```

[LTX-2.3 Distilled INT4 on C500](../../tianyi/platforms/MUXI_C500/ltx23_mlx_q4_cuda/README.md)
uses the same INT4 convrot checkpoint as A100 for the MLX Q4 entry. Generate
15 clips with seeds 42–56, 121 frames per clip at 960 × 544 and 24 fps.
The C500 judges score video only and encode background frames one at a time.
The 16-dimension mean was **0.613573** on C500 and **0.588605** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_mlx_q4_cuda
```

[LTX-2.3 MLX FP16 on C500](../../tianyi/platforms/MUXI_C500/ltx23_mlx_fp16_cuda/README.md)
generates 49 frames at 1024 × 576 and 24 fps for each of the 15 prompts.
The CPU evaluator averages all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_mlx_fp16_cuda
```

LTX-2.3 Transition LoRA generates 25 frames at 576 × 320 and 24 fps from each
frozen text prompt. The CPU scorer averages the 16 VBench dimensions. [Transition LoRA inference](../../tianyi/platforms/MUXI_C500/ltx23_transition_lora/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_transition_lora
```

LTX 2.3 VR-Outpaint generates 97 frames at 768 × 512 and 24 fps from each frozen
text prompt. The CPU scorer applies the 16-dimension VBench protocol. [VR-Outpaint inference](../../tianyi/platforms/MUXI_C500/ltx23_vr_outpaint/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_vr_outpaint
```

LTX-2 Jib Down generates 65 frames at 576 × 320 and 24 fps for each frozen
text prompt. The CPU scorer averages all 16 VBench dimensions. [Jib Down inference](../../tianyi/platforms/MUXI_C500/ltx2_camera_jib_down/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_camera_jib_down
```

[LTX-2 Camera Control Static](../../tianyi/platforms/MUXI_C500/ltx2_camera_static/README.md) uses the same 15 prompts and seeds 42–56 as A100. Each clip has 65 frames at 576 × 320 and 24 fps. The CPU evaluator averages all 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_camera_static
```

LTX 2.3 Distilled Q6_K generates 121 frames with audio at 768 × 512 and 24 fps. The GPU evaluator scores all 15 clips and extracts background embeddings one frame at a time on both platforms. [LTX 2.3 Distilled inference](../../tianyi/platforms/MUXI_C500/ltx_distilled_gguf/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_distilled_gguf
```

Sulphur 2 Q4_K_M generates 241 frames with audio per prompt at 1344 × 768 and 24 fps. The GPU scorer averages 16 VBench dimensions across all 15 prompts. [aman5g inference](../../tianyi/platforms/MUXI_C500/sulphur_2_q4_k_m/README.md) · [Abiray inference](../../tianyi/platforms/MUXI_C500/abiray_sulphur_2_q4_k_m/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_q4_k_m
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model abiray_sulphur_2_q4_k_m
```

Bernini-R 1.3B generates one 81-frame video for each of the 15 prompts. The
CPU scores use the same 16 dimensions as the A100 1-of-5 evaluation.
[Bernini-R inference](../../tianyi/platforms/MUXI_C500/bernini_r_1_3b_diffusers/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_1_3b_diffusers
```

CogVideoX Disney generates 49 frames per prompt and uses the CPU VBench scoring path from its C500 acceptance run.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_disney_3000
```

### MuseV ReferenceNet on C500

[MuseV](../../tianyi/platforms/MUXI_C500/musev/README.md) generates 12 frames
per prompt, using seeds 42–56. The CPU scorer checks the frame count and
computes the mean of the 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model musev
```

To score an A100 run the same way, set `"vbench_score_device": "cpu"` and
`"vbench_background_frame_batch": 1` in the [A100 configuration](../../tianyi/models/musev/config.json)
for the comparison and run `python3 -m evaluation.vbench_t2v.evaluate --model musev`.

### CogVideoX Disney 4000 on C500

Capture the initial BF16 noise for the 15 frozen prompts on one A100 with
the CUDA 12.4 image. Copy the resulting `a100-noise/` directory from the
A100 evaluation run to the same output directory on C500.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/disney4000" GPU_ID=0 \
  bash scripts/run_a100.sh a100-cu124 python3 -m evaluation.vbench_t2v._cogvideox_a100_noise
```

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 \
  --model cogvideox_disney_4000 --output-dir outputs/disney4000
```

The C500 evaluator generates 49 frames per prompt and scores all 16 VBench
dimensions on CPU.

### CogVideoX-2B on C500

[CogVideoX-2B](../../tianyi/platforms/MUXI_C500/zai_cogvideox_2b/README.md)
generates one 49-frame clip at 8 fps per prompt with seeds 42–56.
VBench scores all 16 dimensions on CPU and encodes background features
one frame at a time.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model zai_cogvideox_2b
```

For an A100 comparison, temporarily set `"vbench_score_device": "cpu"`,
`"vbench_background_frame_batch": 1` and `"vbench_decoded_frames": 49`
in the [A100 configuration](../../tianyi/models/zai_cogvideox_2b/config.json),
then run `python3 -m evaluation.vbench_t2v.evaluate --model zai_cogvideox_2b`.

### CogVideoX-5B on C500

[CogVideoX-5B](../../tianyi/platforms/MUXI_C500/zai_cogvideox_5b/README.md)
generates one 49-frame clip at 8 fps per prompt with seeds 42–56.
VBench scores all 16 dimensions on CPU and encodes background features
one frame at a time.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model zai_cogvideox_5b
```

For an A100 comparison, temporarily set `"vbench_score_device": "cpu"`,
`"vbench_background_frame_batch": 1` and `"vbench_decoded_frames": 49`
in the [A100 configuration](../../tianyi/models/zai_cogvideox_5b/config.json),
then run `python3 -m evaluation.vbench_t2v.evaluate --model zai_cogvideox_5b`.

### CogVideoX1.5-5B on C500

Capture the 15 BF16 initial noise tensors on A100 and copy the resulting
`a100-noise/` directory to the C500 evaluation output directory.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/cogvideox15" GPU_ID=0 \
  bash scripts/run_a100.sh a100-cu124 python3 -m evaluation.vbench_t2v._cogvideox_a100_noise \
  --model zai_cogvideox_15_5b
```

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 \
  --model zai_cogvideox_15_5b --output-dir outputs/cogvideox15
```

The evaluator checks 81 frames per video and scores all 16 dimensions on CPU.
With the same initial noise, [CogVideoX1.5-5B](../../tianyi/platforms/MUXI_C500/zai_cogvideox_15_5b/README.md)
scored **0.567996** on C500 and **0.566677** on A100.

daVinci-MagiHuman generates 101 frames at 25 fps for each of the 15 prompts.
VBench scores the video frames with the 16-dimension protocol used for A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model davinci_magihuman_fp8
```

CogVideoX-Fun V1.5 5B InP generates 53 frames at 8 fps for each of the 15 prompts.
The shared 16-dimension scorer measured 0.687881 on C500 and 0.676579 on A100.
[CogVideoX-Fun inference](../../tianyi/platforms/MUXI_C500/cogvideox_fun_v15_5b_inp/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_fun_v15_5b_inp
```

CogVideoX-Fun V1.1 evaluates the HPS and MPS LoRAs on both the 2B and 5B bases.
Each variant runs the same 15 prompts. The reported score averages the four
16-dimension VBench scores. [Reward-LoRA inference](../../tianyi/platforms/MUXI_C500/cogvideox_fun_v11_reward_loras/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_fun_v11_reward_loras
```

AnimateDiff Motion LoRA v1.5.3 generates 16 frames at 6.25 fps per prompt.
The same VBench scorer measured 0.707129 on C500 and 0.701200 on A100.
[AnimateDiff inference](../../tianyi/platforms/MUXI_C500/animatediff_lora_v1_5_3/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_v1_5_3
```

**AnimateDiff camera motion LoRAs**

Each LoRA generates 15 clips of 16 frames. We rescored the clips from both
platforms with the same CPU VBench judges, encoding background features one
frame at a time. The scores below average all 16 dimensions.

C500 uses these settings by default. To reproduce the A100 scores, set
`"vbench_score_device": "cpu"` and `"vbench_background_frame_batch": 1` in
the model's `config.json` before running the A100 evaluator.

| Motion | FPS | C500 | A100 | A100 configuration |
| --- | ---: | ---: | ---: | --- |
| [Zoom In](../../tianyi/platforms/MUXI_C500/animatediff_lora_zoom_in/README.md) | 10 | 0.358017 | 0.358624 | [config.json](../../tianyi/models/animatediff_lora_zoom_in/config.json) |
| [Pan Left](../../tianyi/platforms/MUXI_C500/animatediff_lora_pan_left/README.md) | 10 | 0.373581 | 0.373654 | [config.json](../../tianyi/models/animatediff_lora_pan_left/config.json) |
| [Pan Right](../../tianyi/platforms/MUXI_C500/animatediff_lora_pan_right/README.md) | 8 | 0.379853 | 0.379333 | [config.json](../../tianyi/models/animatediff_lora_pan_right/config.json) |
| [Tilt Down](../../tianyi/platforms/MUXI_C500/animatediff_lora_tilt_down/README.md) | 10 | 0.363230 | 0.363167 | [config.json](../../tianyi/models/animatediff_lora_tilt_down/config.json) |
| [Zoom Out](../../tianyi/platforms/MUXI_C500/animatediff_lora_zoom_out/README.md) | 10 | 0.347864 | 0.350142 | [config.json](../../tianyi/models/animatediff_lora_zoom_out/config.json) |

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_zoom_in
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_pan_left
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_pan_right
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_tilt_down
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lora_zoom_out
```

AnimateDiff Motion Adapter v1.4 produces eight frames at 10 fps per prompt. The
launcher preserves the original GIF frames in a lossless MP4 for CPU VBench scoring.
[AnimateDiff v1.4 inference](../../tianyi/platforms/MUXI_C500/animatediff_motion_v14/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v14
```

[CausVid on C500](../../tianyi/platforms/MUXI_C500/causvid/README.md)
generates 15 clips at 832 × 480 and 16 fps with seeds 42–56. The CPU scorer
checks for 81 frames per clip and averages the 16 VBench dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model causvid
```

CineScale 1.3B generates one 17-frame clip per prompt at 1920 × 1088 and 15 fps. The CPU scorer checks all frames and reports `vbench_macro_mean_16_proxy_17f_1of5`. [CineScale inference](../../tianyi/platforms/MUXI_C500/cinescale_1_3b/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cinescale_1_3b
```

HunyuanVideo 1.5 uses the same 15 prompts and seeds as the A100 run. Its CPU scorer checks all 49 frames and reports the 16-dimension mean in `vbench_16d_macro_mean_b1_15prompt_49frame_proxy`. [HunyuanVideo inference](../../tianyi/platforms/MUXI_C500/hunyuan_video15_480p_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video15_480p_t2v
```

Alice T2V 14B MoE generates 81 frames at 832 × 480 and 16 fps for each of the 15 prompts. The CPU evaluator checks all frames and reports the mean across 16 VBench dimensions. [Alice inference](../../tianyi/platforms/MUXI_C500/alice_t2v_14b_moe/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model alice_t2v_14b_moe
```

Wan2.2 VACE Fun A14B generates 81 frames per prompt and resets TeaCache for each clip. The CPU evaluator reads all frames and uses the same 16 dimensions as the accepted run. [Wan2.2 VACE inference](../../tianyi/platforms/MUXI_C500/wan22_vace_fun_a14b/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_vace_fun_a14b
```

Wan2.2-Fun Reward LoRAs use the same 15 prompts and seeds on both platforms.
The evaluator checks 81 frames per clip and scores all 16 dimensions on CPU.
The C500 archive scored 0.658483 and the A100 rerun with the same encoder
scored 0.681466.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_fun_a14b_reward_loras
```

Wan2.1 Fun 1.3B InP generates 81 frames per prompt at 16 fps with the VideoX-Fun encoder. The evaluator scores the 15 clips on the allocated C500 card and computes background embeddings frame by frame. [Wan2.1 Fun InP inference](../../tianyi/platforms/MUXI_C500/wan21_fun_1_3b_inp/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_1_3b_inp
```

Wan2.1 Fun V1.1 1.3B InP generates 81 frames for each of the same 15 prompts. Its VBench scorer uses the allocated C500 card as in the accepted run. [Wan2.1 Fun inference](../../tianyi/platforms/MUXI_C500/wan21_fun_v11_1_3b_inp/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_v11_1_3b_inp
```

[Wan2.1 Fun V1.1 1.3B Control Camera](../../tianyi/platforms/MUXI_C500/wan21_fun_v11_1_3b_control_camera/README.md)
uses the Pan Left camera path for all 15 prompts. Each clip has 81 frames at
16 fps. C500 scores the 16 VBench dimensions on CPU with frame-by-frame
background embeddings. To use the same scorer settings on A100, set
`"vbench_score_device": "cpu"` and `"vbench_background_frame_batch": 1` in the
[A100 configuration](../../tianyi/models/wan21_fun_v11_1_3b_control_camera/config.json).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_v11_1_3b_control_camera
```

Wan2.1 Fun V1.1 14B Control generates 49 portrait frames per prompt at 8 fps. The C500 scorer uses frame-by-frame CLIP background embeddings from the acceptance run. [Wan2.1 Fun Control inference](../../tianyi/platforms/MUXI_C500/wan21_fun_v11_14b_control/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_v11_14b_control
```

URSA-0.6B-FSQ320 and URSA-1.7B-FSQ320 generate 49 frames per prompt at 512 × 320
and 12 fps. The CPU evaluator scores the same 15 prompts across all 16 VBench
dimensions. [URSA-0.6B inference](../../tianyi/platforms/MUXI_C500/ursa_06b_fsq320/README.md) · [URSA-1.7B inference](../../tianyi/platforms/MUXI_C500/ursa_17b_fsq320/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ursa_06b_fsq320
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ursa_17b_fsq320
```

FastWan2.2 TI2V-5B FullAttn generates 121 frames per prompt at 24 fps. The
scorer uses the allocated C500 and computes background embeddings frame by
frame. [FastWan inference](../../tianyi/platforms/MUXI_C500/fastwan22_ti2v_5b_fullattn/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastwan22_ti2v_5b_fullattn
```

LTX-Video 0.9.1 generates one 161-frame clip per prompt at 704 × 480 and 24 fps. The C500 evaluator computes background embeddings frame by frame and averages 16 VBench dimensions. [LTX-Video 0.9.1 inference](../../tianyi/platforms/MUXI_C500/ltx_video_0_9_1/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_0_9_1
```

The [Lightricks LTX-Video 0.9.1 release](../../tianyi/platforms/MUXI_C500/ltx_video_091/README.md) uses the original decoder defaults. It generates 15 clips of 161 frames each with seeds 42–56. Score both sets on CPU and compare the mean of the 16 VBench dimensions. Use a copy of the A100 videos to keep the original metrics intact.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_091

# After running the A100 evaluation
comparison=$(mktemp -d)
cp -r outputs/ltx_video_091/vbench-t2v15/videos "$comparison/"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_091 \
  --score-only --output-dir "$comparison"
```

[LTX-Video 0.9.7 Dev](../../tianyi/platforms/MUXI_C500/ltx_video_097_dev/README.md)
generates 121 frames at 704 × 512 and 24 fps for each of the 15 prompts.
The CPU scorer averages all 16 dimensions, with background consistency
computed frame by frame. The archived scores were **0.549674** on C500 and
**0.561228** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_097_dev
```

[LTX-Video 0.9.7 Distilled](../../tianyi/platforms/MUXI_C500/ltx_video_097_distilled/README.md)
uses the same 15 prompts and seeds 42–56. Each video contains 121 frames
at 704 × 512 and 24 fps. VBench scores the clips on the accelerator.
The 16-dimension mean was **0.674091** on C500 and **0.699829** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_097_distilled
```

FastWan QAD 1.3B generates 81 frames per prompt at 832 × 480 and 16 fps. The C500 scorer uses the same 15 prompts and seeds as A100 and averages the 16 VBench dimensions. [FastWan QAD inference](../../tianyi/platforms/MUXI_C500/fastwan_qad_1_3b/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastwan_qad_1_3b
```

[FastWan QAD 1.3B SA2](../../tianyi/platforms/MUXI_C500/fastwan_qad_1_3b_sa2/README.md) uses the 15 fixed prompts and seeds 42–56. Each clip has 17 frames at 24 fps. The CPU scorer processes background consistency one frame at a time and averages all 16 dimensions, including the measured scene score of zero. The BF16 SDPA proxy scored **0.710760** on C500 and **0.710062** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastwan_qad_1_3b_sa2
```

CogVideoX-Fun HPS2.1 generates 85-frame clips at 512 × 512 and 8 fps for the 15 frozen prompts. The archived C500 score was 0.661308. [HPS2.1 inference](../../tianyi/platforms/MUXI_C500/cogvideox_fun_v15_hps21/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_fun_v15_hps21
~~~

Tune-A-Video Bear Guitar generates eight frames at 512 × 512 and 8 fps for each of the 15 prompts. [Bear Guitar inference](../../tianyi/platforms/MUXI_C500/tuneavideo_bear_guitar/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideo_bear_guitar
~~~

[Tune-A-VideKO Disney](../../tianyi/platforms/MUXI_C500/tuneavideko_disney/README.md)
uses the same 15 prompts and seeds 42–56 as A100. Prepare the
[noise table](../../tianyi/platforms/MUXI_C500/pyramid_flow_sd3/README.md#inference)
in `outputs/` before generating the 14-frame clips. CPU scoring covers
all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideko_disney
```

[Tune-A-Video Redshift Man Skiing](../../tianyi/platforms/MUXI_C500/tuneavideo_redshift_man_skiing/README.md)
generates eight frames per prompt at 512 × 512 and 8 fps. The CPU evaluator
averages 16 VBench dimensions across the 15 clips. C500 scored 0.710101 and
A100 scored 0.710501.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideo_redshift_man_skiing
~~~

[Tune-A-Video DF Bear Guitar](../../tianyi/platforms/MUXI_C500/tuneavideo_df_bear_guitar/README.md)
generates three 512 × 512 frames at 8 fps for each of the 15 prompts.
The mean over 16 VBench dimensions was **0.675088** on C500 and **0.693256**
on A100. Both sets of videos were scored on CPU with background features
computed one frame at a time. To reproduce this on A100, set
`"vbench_score_device": "cpu"` and `"vbench_background_frame_batch": 1`
in the [A100 configuration](../../tianyi/models/tuneavideo_df_bear_guitar/config.json).

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideo_df_bear_guitar
~~~

AnyFlow FAR Wan 14B generates 81 frames at 832 × 480 and 16 fps. Its four-step generation uses the same prompts and seeds on C500 and A100. [AnyFlow inference](../../tianyi/platforms/MUXI_C500/anyflow_far_wan_14b/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_far_wan_14b
~~~

Mochi 1 Preview decodes 79 frames at 848 × 480 and 30 fps for each prompt. The frozen 16-dimension evaluation runs on CPU. [Mochi inference](../../tianyi/platforms/MUXI_C500/mochi_1_preview/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mochi_1_preview
~~~

PhyMotion Causal Forcing generates 45 frames at 832 × 480 and 16 fps for each prompt. The C500 scorer evaluates all 16 dimensions using the same prompts and seeds as A100. [PhyMotion inference](../../tianyi/platforms/MUXI_C500/phymotion_causal_forcing/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model phymotion_causal_forcing
~~~

RollingForcing generates 81 frames at 832 × 480 and 16 fps on C500.
The runner uses the same 15 prompts and seeds as A100 and scores all 16 VBench dimensions on CPU.
[RollingForcing inference](../../tianyi/platforms/MUXI_C500/rolling_forcing/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model rolling_forcing
~~~

The Wallace and Gromit LoRA uses the frozen 15 prompts verbatim and the 41-frame video preset. The C500 scorer reports the same 16-dimension VBench proxy as A100. [C500 inference](../../tianyi/platforms/MUXI_C500/ltxv_wallace_gromit/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltxv_wallace_gromit
~~~

HunyuanVideo 1.5 LightX2V generates 81 frames at 848 × 480 and 16 fps. It uses the same 15 prompts and seeds on both platforms. The archived C500 score was 0.792352. [HunyuanVideo 1.5 LightX2V inference](../../tianyi/platforms/MUXI_C500/hunyuan_video15_lightx2v_distill/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video15_lightx2v_distill
~~~

FastHunyuan uses 33-frame videos and one sample per prompt. The C500
run scored 0.663072 on this 16-dimension proxy. [FastHunyuan inference](../../tianyi/platforms/MUXI_C500/fast_hunyuan/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fast_hunyuan
```

[LightX2V Wan2.1 14B StepDistill-CfgDistill](../../tianyi/platforms/MUXI_C500/lightx2v_wan21_cfg_distill/README.md)
uses the 15 fixed prompts and seeds 42–56. The CPU evaluator checks for 81 frames
per clip and averages all 16 VBench dimensions. The archived scores were
**0.692545** on C500 and **0.707477** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model lightx2v_wan21_cfg_distill
```

Wan2.1 T2V LightX2V Step Distill uses the same 15 prompts and seeds,
81 frames at 16 fps, and four DMD2 steps on C500. The archived C500 score was
0.683502. [LightX2V inference](../../tianyi/platforms/MUXI_C500/wan21_t2v_lightx2v_distill/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_lightx2v_distill
```

Hotshot-XL generates eight frames at 672 × 384 and 8 fps for each of the 15 prompts. Its evaluator scores all 16 VBench dimensions. [Hotshot-XL inference](../../tianyi/platforms/MUXI_C500/hotshot_xl/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hotshot_xl
```

LTXV Arcane Style generates 41 frames at 768 × 480 and 25 fps with its style trigger and the same 15 prompts as A100. The evaluator scores the 16 VBench dimensions on CPU. [LTXV Arcane inference](../../tianyi/platforms/MUXI_C500/ltxv_arcane_style/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltxv_arcane_style
```

AnimateDiff-Lightning uses the same 15 prompts and 16 VBench dimensions as
A100. The CPU scorer checks all 16 frames in each clip.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lightning_8step
```

Wan2.2 T2V A14B Q3_K_S preserves the 416 × 240 VAE output. CPU scoring uses
all 81 frames in each of the 15 clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b_q3_k_s
```

calcuis Mochi FP8 produces 25 frames at 512 × 512 for each fixed prompt.
The CPU scorer reports all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_mochi_fp8
```

Wan2.1 T2V 1.3B Q4_0 generates 25 frames at 480 × 480 per prompt.
The CPU scorer checks all 15 clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_1_3b_q4_0
```

[AnyFlow Wan 1.3B](../../tianyi/platforms/MUXI_C500/anyflow_wan_13b/README.md#inference)
uses four FlowMap steps for each of the 15 prompts. Prepare the shared
noise table before running the command. The A100 and C500 runners both
write 81 frames at 16 fps. C500 scores the clips on CPU across all 16 dimensions.
The 16-dimension mean was 0.686506 on A100 and 0.688532 on C500.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_wan_13b
```

[AnyFlow Wan 14B](../../tianyi/platforms/MUXI_C500/anyflow_wan_14b/README.md)
uses C500 for generation and A100 for scoring. Generate 15 clips on the
C500 host. Each clip contains 81 frames at 16 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_wan_14b
```

On the A100 host, mount or copy `outputs/anyflow_wan_14b/vbench-t2v15-muxic500`
at the same relative path. Score the saved clips with `a100-cu117-vbench`
and average the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_wan_14b --score-only
```

AnyFlow FAR Wan 1.3B generates 81 frames at 832 × 480 with four FlowMap steps
on the same 15 prompts. The scorer reports all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_far_wan_13b
```

[AMD Hummingbird T2V](../../tianyi/platforms/MUXI_C500/amd_hummingbird_t2v/README.md)
generates 26 frames at 8 fps for each of the 15 prompts. The CPU scorer
evaluates all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model amd_hummingbird_t2v
```

OpenVid STDiT generates 16 frames at 8 fps for each of the 15 frozen prompts.
The shared VBench evaluator reports the mean of the 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model openvid_stdit
```

Kairos 4B Pretrained and Kairos Robot 4B Distilled each generate 81 frames at 16 fps for each of the 15 prompts. The evaluator reports the mean of 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model kairos_pretrained_480p
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model kairos_robot_distilled_480p
```

DREX Potat1 generates a 16-frame clip at 8 fps from each of the 15 frozen prompts.
The evaluator reports the average of all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model drex_potat1
```

EchoShot generates three shots from each frozen prompt. The evaluator checks
119 decoded frames at 16 fps and uses the same 15 VBench dimensions on both
platforms. The archived protocol excludes color from the average.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model echoshot
```

Open-Sora-Plan v1.3.0 scores the same 15 prompts and 33-frame clips as A100
using CPU for the C500 evaluation.
[C500 inference](../../tianyi/platforms/MUXI_C500/open_sora_plan_v13/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model open_sora_plan_v13
```

[Open-Sora v2 on C500](../../tianyi/platforms/MUXI_C500/opensora_v2/README.md)
generates a separate FLUX image for each of the 15 fixed prompts. VBench
scores the 129-frame videos at 24 fps across 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model opensora_v2
```

AIdeaLab-VideoJP generates 48-frame videos for the fixed 15 VBench prompts.
The C500 evaluator scores the 16 dimensions on CPU.
[C500 VideoJP inference](../../tianyi/platforms/MUXI_C500/aidealab_videojp/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model aidealab_videojp
```

### MoviiGen1.1 Q4_K_M on C500

The frozen proxy uses 15 prompts and one 81-frame clip per prompt. It scores
16 dimensions on CPU. The archived C500 score is **0.721715** and the A100
score is **0.721555**.
[Inference setup](../../tianyi/platforms/MUXI_C500/moviigen_1_1_q4_k_m/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model moviigen_1_1_q4_k_m
```

### Wan2.2 Kinestasis on C500

The evaluator generates 49-frame clips for the frozen 15 prompts and scores
all 16 VBench T2V dimensions on CPU. The archived C500 score was **0.684939**
and the A100 score was **0.682324**.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_kinestasis_lora/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_kinestasis_lora
```

### Wan2.2 T2V A14B Q4_K_M on C500

The evaluator scores the frozen 15 native 57-frame MP4s on CPU across all
16 VBench T2V dimensions. The archived C500 score was **0.660953** and the
A100 score was **0.657639**.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_t2v_a14b_q4_k_m/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b_q4_k_m
```

### Wan2.1 T2V 14B with LightX2V on C500

Use the [C500 inference setup](../../tianyi/platforms/MUXI_C500/wan21_lightx2v_t2v_14b/README.md)
to generate 15 clips from the original VBench prompts with seeds 42 through 56.
The evaluator checks that each clip decodes to 81 frames and reports the mean
of 16 VBench dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_lightx2v_t2v_14b
```

To compare the two platforms, score the A100 videos with the same CPU
evaluator. Copy the A100 evaluation directory to the C500 host and run

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_lightx2v_t2v_14b \
  --score-only --output-dir outputs/wan21_lightx2v_t2v_14b/vbench-t2v15
```

### Wan2.1 VACE 14B Q6_K on C500

Run the 15 frozen A100 prompts and seeds, check 81 decoded frames per clip,
and score all 16 dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan21_vace_q6_k/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_vace_q6_k
```

### Lumina-Video f24R960 on C500

The evaluator generates 96 frames for each of the 15 A100 prompts and seeds
and computes the 16 VBench dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/lumina_video/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model lumina_video
```

### InfiniteZoom Mochi on C500

The benchmark uses the 15 frozen A100 prompts and seeds. It checks all 38
encoded frames and scores the 16 VBench dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/infinite_zoom_mochi/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model infinite_zoom_mochi
```

### FakeVace2.2 on C500

FakeVace2.2 generates 81 frames per prompt. The evaluator averages the 16 VBench
dimension scores on CPU. [Inference setup](../../tianyi/platforms/MUXI_C500/fakevace_22/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fakevace_22
```

### FancyVideo T2V on C500

[BirdL/FancyVideo](../../tianyi/platforms/MUXI_C500/fancyvideo/README.md)
uses the 15 frozen prompts with seeds 42–56. The CV-VAE decodes 61 frames
for `video_length=16`. This supplementary evaluation retains all 61 frames
and averages the 16 VBench dimensions on CPU. The standard B1 contract
requires 16 decoded frames.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fancyvideo
```

### UltraWan 1K on C500

The evaluator checks all 81 frames per clip and scores the 16 VBench
dimensions on CPU. [Inference setup](../../tianyi/platforms/MUXI_C500/ultrawan_1k/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ultrawan_1k
```

### LLM-grounded Video Diffusion on C500

The evaluator uses the same manually authored GLIGEN layouts as A100 and
scores eight-frame clips on CPU. This is a 15-prompt proxy using the standard
VBench judges. [Layouts](lvd_layouts.json)
· [Inference setup](../../tianyi/platforms/MUXI_C500/llm_grounded_video_diffusion/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model llm_grounded_video_diffusion
```

### LongCat-Video on C500

[LongCat-Video](../../tianyi/platforms/MUXI_C500/longcat_video/README.md)
generates each of the 15 clips in a separate process on one C500.
The evaluator checks for 93 frames per video and computes the mean of
16 VBench dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model longcat_video
```

### Fable 5 LTX 2.3 on C500

The evaluator generates 33 frames per prompt and averages the 16 standard
VBench dimension scores. [Inference setup](../../tianyi/platforms/MUXI_C500/fable5_ltx/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fable5_ltx
```

### TemporalDiff on C500

The evaluator generates 16 frames for each of the 15 frozen prompts and
averages the 16 VBench dimension scores on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/temporal_diff/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model temporal_diff
```

### Scaled LTXV FP16 on C500

The evaluator checks each 97-frame clip and averages the 16 VBench
dimension scores on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/scaled_ltxv_fp16/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model scaled_ltxv_fp16
```

### LTX 2.3 Dev FP8 on C500

The evaluator generates 121 frames per prompt and averages the 16 VBench
scores on CPU. [Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_dev_fp8/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_dev_fp8
```

#### AnimateDiff Motion Adapter v1.5 on C500

[AnimateDiff v1.5](../../tianyi/platforms/MUXI_C500/animatediff_motion_v15/README.md)
generates 16 frames per prompt at 384 × 384 and 10 fps. The CPU judges
score the 15 clips across all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v15
```

#### AnimateDiff Motion Adapter v1.5-2 on C500

AnimateDiff uses 25 DDIM steps to generate 16 frames at 512 × 512 and
8 fps for each of the 15 official prompts. The CPU evaluator scores
all 16 VBench dimensions. [Inference setup](../../tianyi/platforms/MUXI_C500/animatediff_motion_v15_2/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v15_2
```

#### AnimateDiff Motion Adapter v1.5-3 on C500

AnimateDiff uses 25 Euler ancestral steps to generate 16 frames at 384 × 384
and 10 fps for each of the 15 official prompts. The CPU evaluator scores
all 16 VBench dimensions. [Inference setup](../../tianyi/platforms/MUXI_C500/animatediff_motion_v15_3/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v15_3
```

### Bernini-R MLX BF16 on C500

The evaluator uses the frozen 15-prompt VBench subset, checks all 33
frames per clip and computes the 16-dimension mean on CPU.
[Bernini-R inference](../../tianyi/platforms/MUXI_C500/bernini_r_mlx_bf16/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_mlx_bf16
```

### Bernini-R MLX INT4 on C500

The [INT4 runner](../../tianyi/platforms/MUXI_C500/bernini_r_mlx_int4/README.md)
uses 20 UniPC steps and flow shift 3 for seeds 42–56. Both platforms score
the same 15 prompts on CPU, checking 33 frames per clip and averaging the
16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_mlx_int4
```

### NAVA on C500

NAVA generates 145 frames with audio at 1280 × 704 and 24 fps for each
frozen prompt. The evaluation uses the 16 official VBench dimensions and
runs the four GRIT dimensions on CPU.
[C500 inference](../../tianyi/platforms/MUXI_C500/nava/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nava
~~~

### Boreal-HL v1 on C500

Boreal-HL v1 generates 17 frames at 512 × 512 and 24 fps using the same
15 prompts and seeds as A100. The CPU evaluator averages 16 VBench dimensions.
[C500 inference](../../tianyi/platforms/MUXI_C500/boreal_hl_v1/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model boreal_hl_v1
~~~

### Wan Flat Color V2 on C500

The evaluator generates a nine-frame clip at 480 × 320 and 8 fps for each
of the 15 frozen prompts. The CPU scorer checks the frame counts and averages
all 16 VBench dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan_flat_color_v2/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_flat_color_v2
```

### LongAnimateDiff on C500

LongAnimateDiff generates 32 frames at 512 × 512 and 8 fps for each
frozen prompt. The same 16-dimension CPU evaluator scored **0.705058**
on C500 and **0.691704** on A100 with H.264 output. [C500 inference](../../tianyi/platforms/MUXI_C500/long_animatediff/README.md)

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model long_animatediff
~~~

### LTX-2 Camera Control Dolly Left on C500

The evaluator generates 121 frames at 1024 × 640 and 24 fps for each of the
15 frozen prompts. It checks the frame count and scores the 16 VBench
dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx2_camera_dolly_left/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_camera_dolly_left
```

### ShotStream on C500

The evaluator uses 15 frozen prompts. Each generates one 81-frame shot
at 832 × 480 and 16 fps. The CPU scorer averages all 16 dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/shotstream/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model shotstream
```

### LongLive 2.0 5B on C500

The evaluator checks 29-frame outputs for the 15 frozen text prompts and
averages 16 VBench dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/longlive2_5b/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model longlive2_5b
```

### Calcuis LTXV 0.9.6 Dev F16 on C500

[Calcuis LTXV 0.9.6 Dev F16](../../tianyi/platforms/MUXI_C500/calcuis_ltxv_096_dev_f16/README.md) generates 15 clips of 65 frames each. Set `MUXI_RENDER_DEVICE` to the render node used for generation and VBench scoring.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_ltxv_096_dev_f16
```

### Calcuis HunyuanVideo GGUF on C500

The evaluator checks 73-frame H.264 outputs at 512 × 512 and 24 fps for
the 15 frozen prompts. It scores the same 16 VBench dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/calcuis_hunyuan_video_gguf/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_hunyuan_video_gguf
```

### Wan 2.2 ScatMaster V2 T2V on C500

The evaluator generates one 81-frame clip per frozen VBench prompt and
reports the mean across 16 dimensions. It uses the same 15 prompts, seeds,
and generation settings as the A100 evaluation.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_scat_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_scat_t2v
```

[LTX-2 DeepZoom on C500](../../tianyi/platforms/MUXI_C500/ltx2_deepzoom/README.md)
generates 65 frames for each of the 15 frozen prompts. VBench scores all
16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_deepzoom
```

### QuantStack LTX-2 Dev Q8_0 on MetaX C500

The evaluator uses the same 15 text prompts and seeds as A100, checks
that each clip has 33 frames, and averages the 16 VBench video dimensions
on CPU. [Inference setup](../../tianyi/platforms/MUXI_C500/quantstack_ltx2_dev_q8/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model quantstack_ltx2_dev_q8
```

### Wan2.2 TI2V 5B Q6_K on MetaX C500

The evaluator checks 121 frames for each of the 15 frozen prompts and
averages the 16 VBench dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_ti2v_5b_q6_k/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_ti2v_5b_q6_k
```

### JoyAI-Echo on MetaX C500

The evaluator checks 121 frames for each of the 15 frozen prompts and
averages 16 visual VBench dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/joyai_echo_native/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model joyai_echo_native
```

### Remade Fire on C500

The evaluator checks nine frames for each of the 15 frozen prompts.
Eleven VBench dimensions use their assigned clips and five use all 15 clips.
The reported score averages the 16 dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/remade_fire/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_fire
```

### Remade Tsunami on MetaX C500

Use the [two-card setup](../../tianyi/platforms/MUXI_C500/remade_tsunami/README.md) for all 15 prompts with seeds 42–56. Each output has nine frames at 8 fps. This short-video benchmark averages 16 VBench dimensions on CPU, with one or two assigned clips per dimension.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_tsunami
```

The nine-frame mean was **0.615884** on C500 and **0.613670** on A100.

### Vantage LTX-2.3 Dev Q4_K_M on C500

[Vantage LTX-2.3](../../tianyi/platforms/MUXI_C500/vantage_ltx23_dev_q4/README.md)
generates one 33-frame clip for each of the 15 text prompts. The CPU
evaluator extracts background features one frame at a time and averages
the 16 visual scores. To score A100 clips with the same settings, add
`--score-only` and `--output-dir` pointing to the A100 evaluation directory.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vantage_ltx23_dev_q4
```

### LTX-2.3 CRT Animation on C500

[Prepare the rounding tables](../../tianyi/platforms/MUXI_C500/ltx23_crt_animation/README.md)
before running the 15 frozen prompts with seeds 42–56. Each video has
33 frames at 576 × 320 and 24 fps. The CPU scorer checks the frame count
and averages all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_crt_animation
```

### LTX-2.3 90s Animation on C500

The workflow generates 17 frames at 576 × 320 and 24 fps for each of
the 15 frozen prompts. The CPU evaluator checks frame counts and scores the
16 VBench T2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_90s_animation/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_90s_animation
```

[LTX-2.3 Fantasy Realism on C500](../../tianyi/platforms/MUXI_C500/ltx23_fantasy_realism/README.md)
uses the same 15 prompts and seeds 42–56 as A100. Generate 17 frames per clip
at 576 × 320 and 24 fps, then score all 16 VBench dimensions on the CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_fantasy_realism
```

[LTX-2.3 Pixar Toon on C500](../../tianyi/platforms/MUXI_C500/ltx23_pixar_toon/README.md)
uses the 15 frozen prompts and seeds 42–56. Each clip has 17 frames at
576 × 320 and 24 fps. The launcher corrects rounded MP4 timestamps without
re-encoding either track. The CPU scorer averages all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_pixar_toon
```

To score the original A100 clips with the same CPU evaluator, set `A100_OUTPUT`
to a directory containing the 15 MP4s under `videos/`, named
`vbench-15-000.mp4` through `vbench-15-014.mp4`.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_pixar_toon \
  --score-only --output-dir "$A100_OUTPUT"
```

[LTX-2.3 Soft Enhance on C500](../../tianyi/platforms/MUXI_C500/ltx23_soft_enhance/README.md)
uses the 15 fixed prompts and seeds 42–56. Prepare the sampler table in
the inference guide first. Each clip has 17 frames at 576 × 320 and 24 fps.
The CPU scorer averages 16 dimensions. When GRiT detects no target object,
the color score is zero. The macro mean was 0.583048 on C500 and 0.583035
on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_soft_enhance
```

[LTX-2.3 Post-Apocalyptic on C500](../../tianyi/platforms/MUXI_C500/ltx23_post_apocalyptic/README.md)
generates 15 clips with seeds 42–56. Each clip uses the A100 workflow's
17 frames at 576 × 320 and 24 fps. Scoring runs on the CPU across all
16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_post_apocalyptic
```

[Show-1 Base on C500](../../tianyi/platforms/MUXI_C500/show_1_base/README.md),
[Show-1 SR1](../../tianyi/platforms/MUXI_C500/show_1_sr1/README.md),
and [Show-1 SR2](../../tianyi/platforms/MUXI_C500/show_1_sr2/README.md)
use all five stages for the same 15 prompts and seeds as A100. The CPU scorer
checks for 29 frames per clip and averages the 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model show_1_base
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model show_1_sr1
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model show_1_sr2
```

[Spectro-2B](../../tianyi/platforms/MUXI_C500/spectro_2b/README.md) generates
33 frames per prompt. The CPU scorer uses the same 15 prompts, seeds and
16 dimensions as the A100 evaluation.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model spectro_2b
```

[HYVReward](../../tianyi/platforms/MUXI_C500/hyv_reward/README.md) evaluates the
HPS and MPS adapters separately on the same 15 prompts. Each branch generates
65 frames per clip and writes a separate set of CPU scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hyv_reward
```

[Native Wan-Alpha on C500](../../tianyi/platforms/MUXI_C500/wan_alpha_native/README.md)
uses the same 15 prompts and seeds 42–56 as A100. After preparing the two
lookup tables, run the command below. VBench scores the 49-frame gray-background
previews on CPU and averages all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_alpha_native
```

[Wan-Alpha v2 on C500](../../tianyi/platforms/MUXI_C500/wan_alpha_v2/README.md) uses a Gaussian mask and generates 49 frames for each of the same 15 prompts. The CPU evaluator scores the previews composited over neutral gray and averages the 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_alpha_v2
```

[Wan-Alpha ComfyUI on C500](../../tianyi/platforms/MUXI_C500/wan_alpha_comfy/README.md)
renders the frozen 15 prompts as 33-frame checkerboard previews at 16 fps.
The CPU evaluator averages the 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_alpha_comfy
```

[Remade POV Driving on C500](../../tianyi/platforms/MUXI_C500/remade_pov_driving/README.md)
uses two cards to generate one 29-frame video per prompt. The CPU evaluator
scores all 15 clips across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_pov_driving
```

[Remade Vintage VHS on C500](../../tianyi/platforms/MUXI_C500/remade_vintage_vhs/README.md)
generates the frozen 15 prompts as 29-frame clips at 16 fps. The same
16-dimension CPU evaluator scored C500 **0.66304** and A100 **0.69680**,
a **4.84%** relative difference.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_vintage_vhs
```

[Wan 1.3B Motion Helper on C500](../../tianyi/platforms/MUXI_C500/wan_13b_motion_helper/README.md)
generates one 81-frame clip for each of the 15 A100 prompts with seeds
42–56. The CPU evaluator averages 16 dimensions. This limited comparison
covers only those prompts.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_13b_motion_helper
```

[Wan 1.3B Experimental E14 on C500](../../tianyi/platforms/MUXI_C500/wan_1_3b_exp_e14/README.md)
generates 17 frames per prompt. The CPU evaluator checks all 15 clips and
reports the mean across 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_1_3b_exp_e14
```

[THUDM CogVideoX-2B on C500](../../tianyi/platforms/MUXI_C500/thudm_cogvideox_2b/README.md)
uses the same 15 prompts and seeds as A100. The evaluator checks for 49
frames per clip and reports the mean across 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model thudm_cogvideox_2b
```

[NVIDIA Wan2.2 T2V A14B NVFP4](../../tianyi/platforms/MUXI_C500/nvidia_wan22_t2v_a14b_nvfp4/README.md)
uses the same 15 prompts, seeds and BF16 weights as A100. Each clip has
81 frames at 832 × 480 and 16 fps. The CPU evaluator averages the same
16 VBench dimensions. It scored C500 **0.70466** and A100 **0.71386**,
a **1.29%** relative difference.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nvidia_wan22_t2v_a14b_nvfp4
```

### ModelScope Text-to-Video 1.7B Legacy on MetaX C500

[ModelScope Text-to-Video 1.7B on C500](../../tianyi/platforms/MUXI_C500/modelscope_text_to_video/README.md)
generates 15 clips with seeds 42–56. Each clip has 200 frames at 576 × 320
and 4 fps. The CPU scorer reports the mean of all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model modelscope_text_to_video
```

[ModelScope Legacy](../../tianyi/platforms/MUXI_C500/modelscope_text_to_video_legacy/README.md) generates 16 frames per prompt at 4 fps. Both platforms truncate RGB values to eight bits before encoding. The C500 scorer uses the CPU for all 16 dimensions across the 15 videos.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model modelscope_text_to_video_legacy
```

[KoolCogVideoX-2B on C500](../../tianyi/platforms/MUXI_C500/kool_cogvideox_2b/README.md)
generates 15 clips with 49 frames each. VBench scores scene recognition on CPU and the other 15 dimensions on C500, then averages the 16 scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model kool_cogvideox_2b
```

[Wan2.2 TI2V 5B on C500](../../tianyi/platforms/MUXI_C500/wan22_ti2v_5b/README.md)
uses the 15 original text prompts and CPU seeds 42–56. VBench checks all 121 frames per clip and computes the mean of 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_ti2v_5b
```

[Wan2.1 Fun Reward LoRAs on C500](../../tianyi/platforms/MUXI_C500/wan21_fun_reward_loras/README.md)
uses the HPS2.1 adapter at weight 0.55 and the original 15 text prompts. VBench checks 17 frames per clip and scores all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_reward_loras
```

[Text2Video-Zero Avatar on C500](../../tianyi/platforms/MUXI_C500/text2video_zero_avatar/README.md)
takes the 15 text prompts without Canny inputs. VBench checks four frames per clip and scores all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model text2video_zero_avatar
```

[Sulphur 2 Distilled MLX Q4 on C500](../../tianyi/platforms/MUXI_C500/sulphur_2_distill_mlx_q4/README.md)
uses the short 49-frame workflow with one clip for each of the 15 prompts. VBench scores the video track on CPU and averages the 16 visual dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_distill_mlx_q4
```

[JoyAI-Echo Surgical on C500](../../tianyi/platforms/MUXI_C500/joyai_echo_surgical/README.md)
generates 15 clips with audio. VBench checks 33 frames per clip and reports the mean of 16 visual dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model joyai_echo_surgical
```

[JoyAI-Echo GGUF on C500](../../tianyi/platforms/MUXI_C500/joyai_echo_gguf/README.md)
uses the same 15 prompts and seeds 42–56. VBench scores the 25-frame
videos on CPU across 16 dimensions. Audio is excluded from the score.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model joyai_echo_gguf
```

[Causal Forcing on C500](../../tianyi/platforms/MUXI_C500/causal_forcing/README.md)
uses the chunkwise checkpoint with 15 prompts and device seeds 42–56. VBench checks all 81 frames per clip and scores the 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model causal_forcing
```

[MobileWan on C500](../../tianyi/platforms/MUXI_C500/mobilewan/README.md)
generates the [50-prompt set](fixtures50.json) with CPU seeds 42–91. VBench checks 17 frames per clip and scores 73 prompt–dimension pairs on CPU. The final score is the mean of the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mobilewan
```

[HunyuanVideo on C500](../../tianyi/platforms/MUXI_C500/hunyuan_video_diffusers/README.md)
uses the 15 original prompts and CPU seeds 42–56. VBench checks 61 frames per video at 15 fps and computes the mean of 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_diffusers
```

[Helios-Mid on C500](../../tianyi/platforms/MUXI_C500/helios_mid/README.md)
generates 15 clips using the three-stage schedule and CPU seeds 42–56. VBench checks 33 frames per clip and averages all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model helios_mid
```

[Krea Realtime Video on C500](../../tianyi/platforms/MUXI_C500/krea_realtime_video/README.md)
generates 15 clips with nine blocks per prompt. Each clip has 105 frames at 24 fps. VBench averages 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model krea_realtime_video
```

[Remade Pixar on C500](../../tianyi/platforms/MUXI_C500/remade_pixar/README.md)
uses the text-to-video subset with 15 prompts and device seeds 42–56. VBench checks 33 frames per clip and averages 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_pixar
```

[Text2Video-Zero Anime on C500](../../tianyi/platforms/MUXI_C500/text2video_zero_anime/README.md)
uses the same 15 prompts and seeds 42–56 as A100. Prepare the two rounding
tables in the inference guide first. Each clip has four 256 × 256 frames
at 4 fps. The CPU scorer averages 16 dimensions. The macro mean was
0.589002 on C500 and 0.605544 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model text2video_zero_anime
```

[Text2Video-Zero Arcane on C500](../../tianyi/platforms/MUXI_C500/text2video_zero_arcane/README.md)
uses the 15 text prompts without Canny inputs. The evaluator checks four
frames per clip and scores all 16 dimensions on C500. The macro mean was
0.707105 on C500 and 0.732785 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model text2video_zero_arcane
```

[Remade Animal Documentary on C500](../../tianyi/platforms/MUXI_C500/remade_animal_documentary/README.md)
uses the 15 fixed VBench prompts and seeds 42–56. Set `MUXI_RENDER_DEVICE`
to one allocated render node. Each clip has 9 frames at 480 × 320 and 8 fps.
The CPU scorer gives equal weight to all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_animal_documentary
```

[Remade Zoom Call on C500](../../tianyi/platforms/MUXI_C500/remade_zoom_call/README.md)
uses the 15 fixed VBench prompts and seeds 42–56. Set `MUXI_RENDER_DEVICE`
to one allocated render node. Each clip has 29 frames at 480 × 320 and 16 fps.
The CPU scorer gives equal weight to all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_zoom_call
```

[LongLive-RAG on C500](../../tianyi/platforms/MUXI_C500/longlive_rag/README.md)
uses the 24-latent-frame configuration. Set `MUXI_RENDER_DEVICE` to one allocated
render node for generation and scoring. VBench scores 15 clips of 93 frames
each and averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model longlive_rag
```

[LTX-2.3 Dev GGUF on C500](../../tianyi/platforms/MUXI_C500/ltx23_dev_gguf/README.md)
uses one render node selected by `MUXI_RENDER_DEVICE`. It generates 15 videos
of 33 frames each with seeds 42–56. CPU scoring averages 16 visual dimensions
and excludes audio.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_dev_gguf
```

[SkyReels V2 DF 1.3B 540P on C500](../../tianyi/platforms/MUXI_C500/skyreels_v2_df_1_3b_540p_native/README.md)
generates 15 clips of 129 frames each with seeds 42–56. Set
`MUXI_RENDER_DEVICE` to one allocated render node.
CPU evaluation averages all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_df_1_3b_540p_native
```

[SkyReels V2 DF 14B 540P on C500](../../tianyi/platforms/MUXI_C500/skyreels_v2_df_14b_540p_native/README.md)
generates 15 clips of 97 frames each with seeds 42–56. Set
`MUXI_RENDER_DEVICES` to four comma-separated render nodes on one host.
CPU evaluation averages all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_df_14b_540p_native
```

[SkyReels V2 DF 14B 720P](../../tianyi/platforms/MUXI_C500/skyreels_v2_df_14b_720p_native/README.md)
uses four C500 cards on one host. Set `MUXI_RENDER_DEVICES` to their
comma-separated render nodes. The 15 prompts use seeds 42–56 and produce
121 frames each at 24 fps. The CPU scorer averages 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_df_14b_720p_native
```

[SkyReels V2 T2V 14B 540P](../../tianyi/platforms/MUXI_C500/skyreels_v2_t2v_14b_540p_native/README.md)
uses two C500 cards and the shared `outputs/a100-trig.npz` table. Set
`MUXI_RENDER_DEVICES` to both render nodes, separated by a comma.
The 15 prompts use seeds 42–56. Each clip has 97 frames at 24 fps.
The CPU scorer averages 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_t2v_14b_540p_native
```

[SkyReels V2 T2V 14B 720P on C500](../../tianyi/platforms/MUXI_C500/skyreels_v2_t2v_14b_720p_native/README.md)
uses two cards on one host. Set `MUXI_RENDER_DEVICES` to their comma-separated
render nodes. Seeds 42–56 produce 15 clips of 121 frames at 24 fps. The
CPU scorer averages 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_t2v_14b_720p_native
```

[DAMO Text-to-Video 1.7B on C500](../../tianyi/platforms/MUXI_C500/damo_text_to_video/README.md)
uses the 200-frame configuration for all 15 prompts. Set `MUXI_RENDER_DEVICE`
to the allocated render node. Generation uses seeds 42–56 and the CPU scorer
reports the mean across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model damo_text_to_video
```

[MagicTime on C500](../../tianyi/platforms/MUXI_C500/magictime/README.md)
uses one render node selected by `MUXI_RENDER_DEVICE`. VBench evaluates
15 clips of 16 frames each. The scene dimension runs on CPU, using the same
generated clip as the C500 run. All 16 dimensions carry equal weight.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model magictime
```

[Pyramid-Flow MiniFlux on C500](../../tianyi/platforms/MUXI_C500/pyramid_flow_miniflux/README.md)
uses the 15 prompts in [fixtures.json](fixtures.json) with seeds 42–56.
Each video has 121 frames at 640 × 384 and 24 fps. The CPU evaluator scored
**0.734740** across 16 dimensions on C500, compared with **0.746644** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model pyramid_flow_miniflux
```

[Pyramid-Flow SD3 on C500](../../tianyi/platforms/MUXI_C500/pyramid_flow_sd3/README.md)
uses 15 prompts with seeds 42–56 and 121 frames per clip. Follow the model
guide to export the A100 trigonometric table to `outputs/a100-trig.npz`.
The 16-dimension CPU mean was **0.673022** on C500 and **0.705534** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model pyramid_flow_sd3
```

[MemFlow on C500](../../tianyi/platforms/MUXI_C500/memflow/README.md)
generates 15 short clips with seeds 42–56. Each clip has 117 frames at
832 × 480 and 16 fps. The 16-dimension GPU mean was **0.681850** on C500
and **0.676192** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model memflow
```

[LTX-2 Clay Stop Motion on C500](../../tianyi/platforms/MUXI_C500/ltx2_clay_stop_motion/README.md)
uses the 15 original prompts and seeds 42–56. Each video has 65 frames.
Save the shared lookup table in `outputs/a100-trig.npz` as described in the
inference guide. The 16-dimension CPU mean was **0.682204** on C500 and
**0.658721** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_clay_stop_motion
```

[LTX-2 Fluid Burst on C500](../../tianyi/platforms/MUXI_C500/ltx2_fluid_burst/README.md)
generates 15 clips in separate ComfyUI processes with seeds 42–56. Place
the shared lookup table in `outputs/a100-trig.npz` before running the command.
Each clip has 65 frames. The 16-dimension CPU mean was **0.652235** on C500
and **0.626552** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_fluid_burst
```

[Remade Eye Close Up on C500](../../tianyi/platforms/MUXI_C500/remade_eye_close_up/README.md)
uses 15 text prompts, seeds 42–56 and 33 frames per clip. This evaluation
covers the 400 text-to-video LoRA pairs. The CPU mean over 16 dimensions
was **0.685691** on C500 and **0.687646** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_eye_close_up
```

[FastHunyuan Q4_0 on C500](../../tianyi/platforms/MUXI_C500/fast_hunyuan_q4_0/README.md)
uses 15 prompts with seeds 42–56. Each clip has 97 frames at 960 × 544
and 24 fps. The CPU evaluator scores one clip per prompt and reports
the unweighted mean across the 16 VBench dimensions. With FP32 LLaMA
attention, C500 scored 0.588468 and A100 scored 0.606210.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fast_hunyuan_q4_0
```

[HunyuanVideo T2V Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/hunyuan_video_t2v_q4_k_m/README.md)
starts a fresh ComfyUI process for each of the 15 prompts. Use a host
with AVX-512F and AVX-512DQ for the patch projection. Each clip contains
49 frames at 1280 × 720 and 16 fps. The CPU mean across 16 dimensions
was **0.644959** on C500 and **0.618840** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_t2v_q4_k_m
```

[Scrappy-Doo LTX-2.3 Pixar Toon on C500](../../tianyi/platforms/MUXI_C500/scrappy_pixar_toon/README.md)
uses the 17-frame proxy at 576 × 320. Set the render node and prepare the
lookup table as described in the model guide. Each of the 15 prompts
starts a fresh ComfyUI process. The CPU evaluator averages 16 dimensions.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model scrappy_pixar_toon
```

[LTX-2.3 Distilled NVFP4 on C500](../../tianyi/platforms/MUXI_C500/ltx23_distilled_nvfp4/README.md)
generates one 33-frame clip for each of the 15 prompts. Set
`MUXI_RENDER_DEVICE` to the assigned render node. The CPU evaluator
averages 16 video dimensions and excludes the audio stream.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_distilled_nvfp4
```

[Vantage LTX-2 Dev Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/vantage_ltx2_dev_q4/README.md)
uses the 15 fixed text prompts and seeds 42–56. Set `MUXI_RENDER_DEVICE`
to the assigned render node. The CPU evaluator scores 33 frames per
clip across 16 video dimensions. Audio is excluded from the mean.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vantage_ltx2_dev_q4
```

[TurboWan 2.1 14B on C500](../../tianyi/platforms/MUXI_C500/turbowan21_14b_480p/README.md)
uses 15 prompts and seeds 42–56. VBench scores the 81-frame clips
on CPU and averages all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model turbowan21_14b_480p
```

[TurboWan 2.1 1.3B on C500](../../tianyi/platforms/MUXI_C500/turbowan21_13b_480p/README.md)
uses 15 prompts and seeds 42–56. VBench scores the 33-frame clips
on CPU and averages all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model turbowan21_13b_480p
```

[TurboWan 2.1 14B 720p on C500](../../tianyi/platforms/MUXI_C500/turbowan21_14b_720p/README.md)
generates 15 clips at 1280 × 720 with 81 frames each. The CPU evaluator
averaged **0.696929** on C500 and **0.713236** on A100 over 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model turbowan21_14b_720p
```

### Remade Cyberpunk on C500

[Remade Cyberpunk](../../tianyi/platforms/MUXI_C500/remade_cyberpunk/README.md)
uses the 15 prompts verbatim and seeds 42–56. Each clip has 33 frames at
480 × 320 and 8 fps. The CPU scorer averages 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_cyberpunk
```

The short-clip proxy scored **0.69966** on C500 and **0.68315** on A100.

### Unsloth LTX-2 Dev Q4_K_M on MetaX C500

Follow the [inference instructions](../../tianyi/platforms/MUXI_C500/unsloth_ltx2_dev_q4/README.md)
to prepare the shared lookup table. The 15 text prompts generate 33-frame
videos with audio. CPU VBench scores the visual stream across 16 dimensions.
The mean was 0.625501 on C500 and 0.656782 on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model unsloth_ltx2_dev_q4
```

### Linum-v2 720p on MetaX C500

Prepare the lookup table in the [Linum-v2 guide](../../tianyi/platforms/MUXI_C500/linum_v2_720p/README.md).
The evaluation generates 15 videos with 49 frames each at 1280 × 720.
CPU VBench averages 16 dimensions. C500 scored 0.587817 and A100 scored
0.585393.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model linum_v2_720p
```

### Ghibli Zeroscope MotionDirector on MetaX C500

[MotionDirector](../../tianyi/platforms/MUXI_C500/ghibli_zeroscope_motiondirector/README.md)
uses 15 prompts and renders 16 frames per clip at 16 fps. The 16-dimension
VBench mean was 0.660581 on C500 and 0.665672 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ghibli_zeroscope_motiondirector
```

### HunyuanVideo HeyGen-6 on MetaX C500

Prepare the [noise lookup table](../../tianyi/platforms/MUXI_C500/hunyuan_musubi_heygen_6/README.md#inference).
The 33-frame proxy uses one clip for each of 15 prompts. The mean over 16
VBench dimensions was 0.585065 on C500 and 0.594402 on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_musubi_heygen_6
```

### Remade Doom FPS on MetaX C500

[Remade Doom FPS](../../tianyi/platforms/MUXI_C500/remade_doom_fps/README.md) uses the 15 prompts verbatim with seeds 42–56. The CPU scorer evaluates 33 frames per clip at 480 × 320 and 8 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_doom_fps
```

The mean across 16 dimensions was **0.69974** on C500 and **0.67038** on A100.

### HunyuanVideo Cartoon LoRA on MetaX C500

[Cartoon LoRA](../../tianyi/platforms/MUXI_C500/hunyuan_cartoon_lora/README.md)
uses seeds 42–56 for the 15 prompts. The proxy scores one 33-frame clip
per prompt at 512 × 320 and 24 fps. The CPU mean over 16 dimensions
was **0.534366** on C500 and **0.557997** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_cartoon_lora
```

### HunyuanVideo AnimeShots on MetaX C500

[AnimeShots](../../tianyi/platforms/MUXI_C500/hunyuan_video_anime_shots/README.md) generates 15 clips with seeds 42–56. Each prompt has one `anime` prefix. The CPU evaluator checks 129 frames per clip at 960 × 544 and 24 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_anime_shots
```

The 16-dimension VBench mean was **0.53471** on C500 and **0.54906** on A100.

### Wan2.2 UnifiedReward Flex on MetaX C500

[UnifiedReward Flex](../../tianyi/platforms/MUXI_C500/wan22_unifiedreward_flex/README.md) generates nine frames for each of the 15 prompts at 448 × 256 and 8 fps. The CPU evaluator extracts background features one frame at a time.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_unifiedreward_flex
```

The mean across 16 dimensions was **0.68244** on C500 and **0.68351** on A100.

### AnimeGen T2V Q6_K on MetaX C500

[AnimeGen Q6_K](../../tianyi/platforms/MUXI_C500/animegen_t2v_q6_k/README.md) runs the same 15 prompts and seeds 42–56 as A100. Both platforms save the 81 frames as animated WebP at quality 95 and convert them to H.264 at 16 fps. The CPU evaluator averages all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animegen_t2v_q6_k
```

The VBench mean was **0.69972** on C500 and **0.70387** on A100.

### AnimeGen T2V on MetaX C500

[AnimeGen](../../tianyi/platforms/MUXI_C500/animegen_t2v/README.md) generates 15 clips of 81 frames each at 832 × 480 and 16 fps. The CPU scorer uses all 16 dimensions and computes background features frame by frame.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animegen_t2v
```

The VBench mean was **0.68510** on C500 and **0.71284** on A100.

### Self Gradient Forcing on MetaX C500

[Self-Forcing DMD](../../tianyi/platforms/MUXI_C500/self_forcing_dmd/README.md) generates 15 clips of 81 frames each. The CPU judges score the same 16 dimensions as on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model self_forcing_dmd
```

[Self Gradient Forcing](../../tianyi/platforms/MUXI_C500/self_gradient_forcing/README.md) generates 963 latent frames per prompt. Each of the 15 clips decodes to 3,849 frames at 832 × 480 and 16 fps. The CPU scorer uses the full clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model self_gradient_forcing
```

The mean across 16 VBench dimensions was **0.70064** on C500 and **0.70300** on A100.

### HunyuanVideo FP8 on MetaX C500

[HunyuanVideo FP8](../../tianyi/platforms/MUXI_C500/hunyuan_video_fp8/README.md) uses two C500 cards for generation and CPU scoring. The 15-prompt proxy uses 17 frames per clip at 1280 × 720 and 24 fps. The full B1 protocol calls for 129 frames and more clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_fp8
```

The mean over 16 dimensions was **0.58344** on C500 and **0.58463** on A100. On both platforms the detector missed the target in the color prompt, so the color score was zero.

### Wan2.2 T2V-A14B Native on MetaX C500

[Wan2.2 T2V-A14B](../../tianyi/platforms/MUXI_C500/wan22_t2v_a14b_native/README.md) uses two cards for denoising and one for VAE decoding. The 15-prompt evaluation uses 17 frames per clip at 832 × 480 and 16 fps. The CPU scorer extracts background features frame by frame.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b_native
```

The mean over 16 dimensions was **0.64862** on C500 and **0.65957** on A100.

### Potat1 on C500

Generate one 12-frame clip for each of the 15 fixed prompts using device seeds 42 through 56. Keep the native 4 fps and round the RGB values before encoding. Score all 16 assigned dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/potat1/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model potat1
```

### Native Wan2.2 TI2V-5B on C500

Use the [native text-to-video pipeline](../../tianyi/platforms/MUXI_C500/wan22_ti2v_5b_native/README.md) to generate 15 clips with seeds 42 through 56. The evaluator checks for 121 frames per clip and averages the 16 VBench dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_ti2v_5b_native
```

### Motif-Video 2B on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/motif_video_2b/README.md) to build the image and select a card. The BF16 pipeline generates 15 clips of 121 frames each. The CPU judges extract background features one frame at a time and report the mean of all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model motif_video_2b
```

### DCM Hunyuan on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/dcm_hunyuan/README.md) to build the image and select a card. The four-step sampler produces one 29-frame clip for each of the 15 prompts. The CPU judges extract background features one frame at a time and report the mean of 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model dcm_hunyuan
~~~

### HiAR on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/hiar/README.md) to build the image and select a card. The timestep-first sampler generates 81 frames for each of the 15 prompts. The CPU judges extract background features one frame at a time and report the mean of 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hiar
~~~

### LTX 2.3 FP8 Quants on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/ltx23_quants/README.md) to build the shared image and select a card. The evaluator uses the 15 A100 prompts and seeds 42 through 56. Each clip has 121 frames and an audio track. The CPU judges score the video across all 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_quants
~~~

### Sulphur 2 Distilled FP8 on MetaX C500

Build the shared image and select a card using the [inference instructions](../../tianyi/platforms/MUXI_C500/sulphur_2_distilled_fp8/README.md). The evaluator generates 15 clips using the A100 prompts and seeds 42 through 56. It checks for 65 frames per clip and reports the mean of 16 visual dimensions on C500.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_distilled_fp8
~~~

### SANA-Video 2B 480p on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/sana_video_2b_480p/README.md) to build the image and select a card. The evaluator uses the same 15 prompts and seeds 42 through 56 as A100. It checks for 81 frames per clip, extracts background features one frame at a time on CPU and reports the mean of 16 VBench scores.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sana_video_2b_480p
~~~

### Wan2.1 T2V FusionX Q6_K on MetaX C500

Follow the [FusionX setup](../../tianyi/platforms/MUXI_C500/wan21_t2v_fusionx_q6_k/README.md)
to select a card. The evaluator generates 15 H.264 videos, checks that each has
81 frames and averages the 16 VBench dimensions. The archived scores were
**0.706024** on C500 and **0.706651** on A100.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_fusionx_q6_k
~~~

### Wan2.1 T2V 1.3B F16 GGUF on MetaX C500

Use the [F16 GGUF setup](../../tianyi/platforms/MUXI_C500/wan21_t2v_1_3b_f16_gguf/README.md) to build the shared image and select a card. The evaluator generates one 81-frame clip per prompt with seeds 42 through 56. It scores the 15 clips on CPU and averages the 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_1_3b_f16_gguf
~~~

### LTX-Video 0.9.8 2B Distilled on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/candle_ltx_video_098_2b/README.md) to build the image and select a card. The evaluator uses the 15 Candle prompts with seeds 42 through 56. It checks for 97 frames per clip and reports the mean of 16 VBench dimensions on CPU.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model candle_ltx_video_098_2b
~~~

### RAVEN 1.3B on MetaX C500

Follow the [RAVEN setup](../../tianyi/platforms/MUXI_C500/raven/README.md) to build the shared image and select a card. The evaluator runs 15 prompts with seeds 42 through 56, checks for 81 frames per clip and computes the mean of 16 VBench dimensions on CPU.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model raven
~~~

### FastMochi NF4 on MetaX C500

Use the [FastMochi setup](../../tianyi/platforms/MUXI_C500/fastmochi_nf4/README.md) and run the evaluator from the repository root.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastmochi_nf4
~~~

The evaluator generates 15 clips from the [VBench prompts](fixtures.json) with seeds 42 through 56 and checks for 163 frames per clip. The CPU judges extract background features one frame at a time and write the mean of 16 dimensions to `outputs/fastmochi_nf4/vbench-t2v15-muxic500/vbench_metrics.json`.

### Motif-Video 2B Q5_K_M on MetaX C500

Prepare the [initial noise table](../../tianyi/platforms/MUXI_C500/motif_video_2b_q5_k_m/README.md#inference) before running the 15 fixed prompts with seeds 42 through 56.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model motif_video_2b_q5_k_m
~~~

The evaluator checks for 121 frames per video and scores all 16 VBench dimensions on CPU. The per-dimension scores and their mean are in `outputs/motif_video_2b_q5_k_m/vbench-t2v15-muxic500/vbench_metrics.json`.

### FollowCam Redmond on MetaX C500

The [FollowCam runner](../../tianyi/platforms/MUXI_C500/followcam_redmond_wan/README.md)
uses both Wan2.2 adapters and CPU seeds 42–56. It generates 15 clips of 81
frames at 832 × 480. The CPU scorer averages all 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model followcam_redmond_wan
```

### Remade Abandoned Places on MetaX C500

The [Abandoned Places runner](../../tianyi/platforms/MUXI_C500/remade_abandoned_places/README.md)
generates 15 clips with seeds 42–56. The CPU evaluator reads all 33 frames
from each clip and reports the mean across 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_abandoned_places
```

### Flow Oil Wan 14B on MetaX C500

The [two-card runner](../../tianyi/platforms/MUXI_C500/flow_oil_wan14b/README.md)
generates 15 clips at 832 × 480. Seeds 42 and 43 use uncached T5 embeddings.
The next 13 prompts reuse the negative prompt embedding in a fresh process.
The CPU scorer averages 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model flow_oil_wan14b
```

The [original A100 example](../../tianyi/models/flow_oil_wan14b/README.md)
uses 480 × 320. For a paired 832 × 480 run, use the A100 Wan2.1 image with
the same Python entry point. On the A100 host, export `GPU_ID` with the two
assigned indices separated by a comma. Generate both batches from the frozen prompts.

```sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/flow_oil_wan14b/a100-832x480"
python3 -B -c 'from pathlib import Path; from evaluation.vbench_t2v.evaluate import write_requests; write_requests(Path("outputs/flow_oil_wan14b/a100-832x480"), {})'
head -n 2 "$TIANYI_OUTPUT_DIR/requests.jsonl" > "$TIANYI_OUTPUT_DIR/first.jsonl"
tail -n +3 "$TIANYI_OUTPUT_DIR/requests.jsonl" > "$TIANYI_OUTPUT_DIR/remaining.jsonl"
for batch in first remaining; do
    bash scripts/run_a100.sh a100-cu124-wan21 \
        env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
        NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 GLOO_SOCKET_IFNAME=lo \
        python -m torch.distributed.run --standalone --nproc-per-node=2 \
        --module tianyi.platforms.MUXI_C500.flow_oil_wan14b.infer \
        --requests "/outputs/$batch.jsonl"
done
bash scripts/run_a100.sh a100-cu117-vbench-cpu \
    python -m evaluation.vbench_t2v._score --expected-frames 9 --device cpu \
    --metric-name vbench_macro_mean_16dims_T2V_proxy_15prompts_9f_832x480_12step
```

The 16-dimension mean at 832 × 480 was **0.622011** on A100 and **0.625329**
on C500.

### T2V-Turbo MS on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/t2v_turbo_ms/README.md#inference)
to prepare `outputs/a100-trig.npz`. The runner generates 15 clips with seeds
42–56. VBench scores all 16 frames per clip on CPU, processes background
consistency one frame at a time and averages the 16 dimension scores.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model t2v_turbo_ms
```

### T2V-Turbo VC2 on MetaX C500

The [T2V-Turbo VC2 runner](../../tianyi/platforms/MUXI_C500/t2v_turbo_vc2/README.md)
generates 15 clips using four steps, guidance 7.5 and seeds 42–56. VBench
decodes all 16 frames per clip, scores background consistency frame by
frame and reports the mean across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model t2v_turbo_vc2
```

### HunyuanVideo-tuxemons on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/hunyuanvideo_tuxemons/README.md)
generates one 33-frame clip per [VBench prompt](fixtures.json) at 768 × 768
and 15 fps. It uses seeds 42–56, 30 steps and LoRA strength 1.2.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuanvideo_tuxemons
```

The CPU judges write the 16 scores and their unweighted mean
`vbench_macro_mean_16` to
`outputs/hunyuanvideo_tuxemons/vbench-t2v15-muxic500/vbench_metrics.json`.
Use `--score-only` to score the existing clips again.

### Krea Realtime Video FP8 on MetaX C500

The [two-card runner](../../tianyi/platforms/MUXI_C500/krea_realtime_video_fp8/README.md)
uses the revised 15-prompt set. At position 10, seed 52 uses VBench
source index 643, a boat sailing along the Seine. Each clip contains 102
frames at 24 fps. The CPU judges average 16 dimensions with equal weight.
On this set, A100 scored 0.714917 and C500 scored 0.717099.
The [A100 default command](../../tianyi/models/krea_realtime_video_fp8/README.md)
uses the original prompt set, which scored 0.709671.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model krea_realtime_video_fp8
```

To compare A100 on the revised set, copy `requests.jsonl` and `fixtures.json`
from `outputs/krea_realtime_video_fp8/vbench-t2v15-muxic500/` to a separate
directory on the A100 host. Use that directory for both commands so generation
and scoring share the same clip IDs.

```sh
export TIANYI_OUTPUT_DIR=/path/to/krea-a100
GPU_ID=0,1 bash tianyi/models/krea_realtime_video_fp8/run.sh --requests /outputs/requests.jsonl
GPU_ID=0 bash scripts/run_a100.sh a100-cu117-vbench python -m evaluation.vbench_t2v._score \
  --fixtures /outputs/fixtures.json --expected-frames 102 --framewise-background
```

### Arcane Jinx LTX 2.3 on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/arcane_jinx_ltx/README.md)
generates 15 clips with seeds 42–56, eight steps and CFG 4. VBench checks
all 33 frames per clip and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model arcane_jinx_ltx
```

### Wan2.2 T2V A14B Diffusers on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/wan22_t2v_a14b/README.md#inference)
to build the shared image with the patch projection kernel. The evaluator
generates 15 clips of 81 frames with CPU seeds 42–56 and averages 16
VBench dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b
```

### LightX2V Wan2.1 CausVid on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/lightx2v_wan21_causvid/README.md#inference).
The evaluator generates 15 clips of 225 frames with seeds 42–56. It scores
all 16 dimensions on CPU, extracting background features one frame at a time.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model lightx2v_wan21_causvid
```

### Mochi Dissolve LoRA on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/mochi_lora_dissolve/README.md#inference)
to generate 15 videos with the LoRA at scale 1. Each video must decode
to 37 frames at 8 fps. The CPU scorer averages 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mochi_lora_dissolve
```

### Mochi 1 Transformer 42 on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/mochi_1_transformer_42/README.md#inference).
The evaluator checks that each of the 15 clips decodes to 85 frames. It
computes background features frame by frame and averages all 16 VBench
dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mochi_1_transformer_42
```

### Wan2.1-Fun-1.3B-Control on MetaX C500

The [Control runner](../../tianyi/platforms/MUXI_C500/wan21_fun_1_3b_control/README.md)
uses the 15 text prompts without control videos, camera paths or reference
images. Follow the runner's setup instructions to prepare `outputs/a100-trig.npz`.
The C500 scorer evaluates 17-frame clips across 16 VBench dimensions.
For a paired comparison, export the A100 clips with `writer` set to
`videox` in the [A100 configuration](../../tianyi/models/wan21_fun_1_3b_control/config.json).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_1_3b_control
```

### SANA-Video 2B 480p Native on MetaX C500

Follow the [native runner setup](../../tianyi/platforms/MUXI_C500/sana_video_2b_480p_native/README.md#inference).
The evaluator generates 15 clips, checks for 81 frames per clip and averages
16 VBench dimensions. The native checkpoint scored 0.783719 on C500 and
0.759864 on A100.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sana_video_2b_480p_native
```

### Ziyaad30 Pyramid-Flow SD3 on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/ziyaad_pyramid_flow_sd3/README.md#inference)
to prepare `outputs/a100-trig.npz`. VBench uses seeds 42–56 for the 15 prompts
and checks 121 frames per clip. The CPU judges scored 16 dimensions, with a
mean of 0.720660 on C500 and 0.732256 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ziyaad_pyramid_flow_sd3
```

### Allegro T2V 40 × 720p on MetaX C500

[Allegro](../../tianyi/platforms/MUXI_C500/allegro_t2v_40x720p/README.md)
generates 15 clips of 40 frames each with CPU seeds 42–56. The text
encoder receives cleaned prompts on both platforms. VBench scores the
clips on CPU across 16 dimensions. The mean was 0.695910 on C500
and 0.703152 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model allegro_t2v_40x720p
```

### NOVA D48W1024 OSP480 on MetaX C500

Follow the [NOVA setup](../../tianyi/platforms/MUXI_C500/nova_d48w1024_osp480/README.md#inference)
to prepare the shared sine table. The evaluator generates 15 clips of 33 frames
at 768 × 480 and 12 fps, then scores all 16 VBench dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nova_d48w1024_osp480
```

### SANA-Video 2B 720p on MetaX C500

[SANA-Video 2B](../../tianyi/platforms/MUXI_C500/sana_video_2b_720p/README.md)
generates 15 clips at 1280 × 704 with 81 frames each. The CPU evaluator
checks the frame count and reports the mean of 16 VBench dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sana_video_2b_720p
```

### SHINE SHUTTLE V1 on MetaX C500

[SHINE SHUTTLE](../../tianyi/platforms/MUXI_C500/shine_shuttle_v1/README.md)
uses the 15 VBench prompts to generate 49-frame clips at 848 × 480.
The evaluator scores all 16 dimensions on CPU and reports their mean.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model shine_shuttle_v1
```

### NVIDIA Wan2.2 T2V A14B FP8 on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/nvidia_wan22_t2v_a14b_fp8/README.md#inference).
The evaluator uses the same 15 prompts and CPU seeds as A100. It checks
17 frames per clip and scores all 16 VBench dimensions on CPU. The C500
mean was **0.733576** against the A100 reference of **0.732407**.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nvidia_wan22_t2v_a14b_fp8
```

### SkyReels V1 Hunyuan T2V on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/skyreels_v1_hunyuan_t2v/README.md#inference) to prepare the rounding tables and select one card. Run from the repository root.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v1_hunyuan_t2v
```

The launcher generates 97 frames for each of the 15 prompts with seeds 42–56. VBench runs on the same card after generation. The mean across the 16 dimensions was 0.634858 when scoring the archived C500 videos on GPU. The A100 score was 0.645365.

### AnimateLCM on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/animate_lcm/README.md#inference)
and run the following command to generate 15 clips and score all 16 VBench
dimensions on the selected C500.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animate_lcm
```

The mean across the 16 dimensions was **0.711649** on C500 and **0.709262** on A100.
