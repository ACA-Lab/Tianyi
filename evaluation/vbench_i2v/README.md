# VBench image-to-video evaluation

From the repository root, generate and evaluate the frozen 15 image-conditioned videos with one A100.

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_audio_reactive
```

The launcher downloads the official 1:1 condition images, runs the model once for each of the 15 requests, then decodes every frame. The official VBench 0.1.5 judges use each prompt's annotated dimensions. The final metric is the arithmetic mean of the ten dimension scores. The raw judge outputs are in `outputs/ltx_audio_reactive/vbench-i2v15/vbench/vbench_i2v_eval_results.json`, and the summary is in `vbench_metrics.json` one directory above. [VBench-I2V](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_i2v)

For the archived Cosmos Predict2 Video2World proxy, the launcher still submits all 15 requests. The scorer requires the documented native refusal and evaluates the 14 generated clips. The summary lists the refused fixture and the sample count for each dimension.

The `a100-cu117-vbench` evaluator uses Python 3.10, PyTorch 2.0.1 with CUDA 11.7, DreamSim 0.2.1, DINO ViT-B/16, and CoTracker2. The first evaluation fetches the selected weights into the Hugging Face cache. The mirror contains the same weights used by the individual judges, including the five DreamSim ensemble files. CoTracker is supplied under its upstream non-commercial terms. [Frozen judge weights](https://huggingface.co/dc-ai/vbench_pretrained_models/tree/d6ddad44430e861088ae49409dac073d04dc7e12) · [DreamSim](https://github.com/ssundaram21/dreamsim/releases/tag/v0.2.0-checkpoints) · [CoTracker license](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/LICENSE.md)

The archived A100 run for `ltx_audio_reactive` decoded all 15 videos and scored **0.7867098641173498**. Each row below is the archived aggregate from the official judge. VBench evaluates the subjects, backgrounds, and camera prompts on different subsets.

| Dimension | Videos | Score |
| --- | ---: | ---: |
| I2V subject | 5 | 0.943199 |
| I2V background | 5 | 0.939078 |
| Camera motion | 5 | 0.400000 |
| Subject consistency | 5 | 0.900228 |
| Background consistency | 5 | 0.929834 |
| Aesthetic quality | 10 | 0.532620 |
| Imaging quality | 10 | 0.675959 |
| Temporal flickering | 10 | 0.960247 |
| Motion smoothness | 5 | 0.985934 |
| Dynamic degree | 5 | 0.600000 |

## MetaX C500

Build the shared C500 image and select a render node. The evaluator downloads the same 15 conditions and pinned judge weights, generates the videos, and writes the ten-dimension summary to `outputs/<model>/vbench-i2v15-muxic500/vbench_metrics.json`. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vace_wan21_1_3b_preview
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_native_vace_1_3b
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_video_diffusion_img2vid
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_video_diffusion_xt
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vdo_svd_xt_1_1
```

[SVI 2.0 on Wan2.2](../../tianyi/platforms/MUXI_C500/svi_wan22/README.md)
uses each input image as the first frame and the reference for one 81-frame
clip. The CPU judges evaluate all 15 clips with seeds 42–56.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model svi_wan22
```

[SVD-XT 1.1 TensorRT export on C500](../../tianyi/platforms/MUXI_C500/stable_video_diffusion_xt_tensorrt/README.md)
uses only the 15 condition images. Each video has 25 frames at 10 fps.
The CPU mean over ten dimensions was **0.773247** on C500. A100 scored
**0.774963**.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_video_diffusion_xt_tensorrt
```

ABot-World 0.5B LF generates 21 frames for each of the 15 image and prompt pairs. Both platforms score the ten VBench-I2V dimensions on GPU with TF32 disabled. [ABot-World inference](../../tianyi/platforms/MUXI_C500/abot_world_0_5b_lf/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model abot_world_0_5b_lf
```

Wan2.1 I2V 14B with LightX2V generates 81 frames for each of the 15 image and prompt pairs. Its ten VBench judges run on CPU, as in the C500 acceptance run.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_lightx2v_i2v_14b
```

Wan 2.2 General I2V uses the same 15 inputs and seeds and scores 17-frame videos on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_general_i2v_lora
```

Phantom-Wan 1.3B uses one subject image for each of the same 15 prompts. VBench decodes all 81 frames and scores the ten dimensions on C500.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model phantom_wan_1_3b
```

[Phantom Wan FusionX Q6_K](../../tianyi/platforms/MUXI_C500/phantom_wan14b_fusionx_q6_k/README.md)
uses each of the 15 images in both subject slots with seeds 42 through 56.
The CPU evaluator scores all ten dimensions on the 25-frame clips.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model phantom_wan14b_fusionx_q6_k
```

[TurboWan 2.2 A14B](../../tianyi/platforms/MUXI_C500/turbowan22_a14b_i2v/README.md)
generates 81 frames per image at 16 fps. The 15 square inputs yield
960 × 960 videos. VBench computes the mean of ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model turbowan22_a14b_i2v
```

LTX 2.3 Audio-Reactive generates 241 frames at 24 fps per reference image and prompt. The 15 clips use the same beat track as the A100 run. [Audio-Reactive inference](../../tianyi/platforms/MUXI_C500/ltx_audio_reactive/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_audio_reactive
```

[fal Audio Reactive v2](../../tianyi/platforms/MUXI_C500/fal_ltx_audio_reactive/README.md) uses the same 15 image and caption pairs with its own five-second beat track. The evaluator checks all 121 frames per clip and averages the ten official VBench-I2V scores on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model fal_ltx_audio_reactive
```

Allegro TI2V uses the same first-frame inputs, prompts and seeds as A100. It generates 88 frames for each clip and scores all ten VBench I2V dimensions on CPU. [Allegro TI2V inference](../../tianyi/platforms/MUXI_C500/allegro_ti2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model allegro_ti2v
```

SEINE uses the first reference frame and generates 16 frames at 8 fps for each of the 15 VBench pairs. The evaluator runs the ten judges on C500. [SEINE inference](../../tianyi/platforms/MUXI_C500/seine/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model seine
```

MOVA-360p generates 193 video frames and a synchronized audio track for each reference image and prompt. The ten VBench I2V dimensions score the video stream. [MOVA inference](../../tianyi/platforms/MUXI_C500/mova_360p/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model mova_360p
```

ATI applies the official fish trajectory to all 15 reference images, with the same prompts and seeds as A100. It generates 81 frames per clip and runs the VBench judges on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ati
```

SkyReels V1 Hunyuan I2V generates 49 frames for each reference image. The
shared C500 image uses two cards for inference and scores the ten dimensions
on CPU. [SkyReels V1 inference](../../tianyi/platforms/MUXI_C500/skyreels_v1_hunyuan_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v1_hunyuan_i2v
```

[SkyReels V2 I2V 1.3B](../../tianyi/platforms/MUXI_C500/skyreels_v2_i2v_1_3b_540p_native/README.md)
generates 97 frames at 24 fps for each of the 15 reference images. The
CPU scorer checks each clip and averages ten VBench dimensions. To match
the scoring setup on A100, set `"vbench_i2v_score_device": "cpu"` and
`"vbench_i2v_expected_frames": 97` in the
[A100 configuration](../../tianyi/models/skyreels_v2_i2v_1_3b_540p_native/config.json).
With an empty shared Hugging Face cache, run C500 first to download the
XLM-R tokenizer into the model snapshot. The ten-dimension mean was
0.850208 on A100 and 0.827159 on C500 with CPU scoring.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_i2v_1_3b_540p_native
```

[SkyReels V2 I2V 14B 720P](../../tianyi/platforms/MUXI_C500/skyreels_v2_i2v_14b_720p_native/README.md)
uses one C500 to animate the same 15 reference images as A100. Each clip
has 121 frames at 24 fps. The CPU scorer averages ten VBench-I2V dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_i2v_14b_720p_native
```

CogVideoX1.5 Prompt Camera Motion applies its camera adapter to the same 15 image and prompt pairs, with bicubic conditioning and 81 frames per clip. Its ten VBench judges run on CPU on both platforms.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cogvideox_camera_motion
```

LTX-Video 0.9.7 Canny and Depth convert each of the 15 reference images to a static control clip. Their ten VBench judges run on CPU and check all 17 frames per clip. [Canny inference](../../tianyi/platforms/MUXI_C500/ltx097_canny_control/README.md) · [Depth inference](../../tianyi/platforms/MUXI_C500/ltx097_depth_control/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx097_canny_control
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx097_depth_control
```

AnimateDiff SparseCtrl RGB uses the frozen reference image at frame zero and writes 16 frames at 10 fps. [SparseCtrl RGB inference](../../tianyi/platforms/MUXI_C500/animatediff_sparsectrl_rgb/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model animatediff_sparsectrl_rgb
```

LTX-2.3 Distilled generates 121 frames at 24 fps for each of the same 15 pairs. Its ten VBench judges run on C500.

LTX-2.3 Split Distilled generates 33 frames with audio at 24 fps and runs the ten VBench I2V judges on CPU. [Split Distilled inference](../../tianyi/platforms/MUXI_C500/ltx23_split_distilled/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_distilled_diffusers_i2v
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_split_distilled
```

LTX-2.3 Cinemagraph uses the 25-frame silent output from its two-stage
workflow. The ten VBench judges run on CPU. [Cinemagraph inference](../../tianyi/platforms/MUXI_C500/ltx23_cinemagraph_lora/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_cinemagraph_lora
```

SkyReels-V2 I2V Q3_K_S generates 49 frames at 24 fps for each pair and runs the ten VBench judges on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_i2v_540p_q3_k_s
```

Wan2.2 Fun A14B Control applies the author's pose clip to each of the 15 frozen reference images and prompts. The ten VBench judges run on C500 and check all 81 frames per clip.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_fun_a14b_control
```

Wan2.2-Fun-A14B-InP uses all 15 frozen inputs and checks 81 frames per clip.
The evaluation averages ten dimensions. Background consistency uses GPU FP16
CLIP, and the other nine dimensions run on CPU. With the VideoX-Fun writer,
the C500 archive scored 0.841329 and the A100 rerun scored 0.858878.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_fun_a14b_inp
```

Wan 2.2 Bernini FP8 uses all 15 frozen image and prompt pairs. Both platforms generate 17 frames at 320 × 320 and 8 fps, then score the ten VBench-I2V dimensions on CPU. [Bernini inference](../../tianyi/platforms/MUXI_C500/wan22_bernini_fp8/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_bernini_fp8
```

Remade Deflate generates 33 frames per reference at 480 × 320 and 8 fps with the original prompts. The C500 evaluator runs the ten VBench-I2V dimensions on CPU and reports `vbench_i2v_macro_mean_10_15sample_proxy`. [Remade Deflate inference](../../tianyi/platforms/MUXI_C500/remade_deflate/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_deflate
```

Remade Crush uses the 15 original image and prompt pairs, with 33 frames at 480 × 320 and 8 fps. Both platforms use the CPU evaluator for the ten VBench-I2V dimensions. [Remade Crush inference](../../tianyi/platforms/MUXI_C500/remade_crush/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_crush
```

Remade Car Chase uses the same 15 image and prompt pairs, with 49 frames at 832 × 480 and 16 fps. The CPU evaluator scores ten dimensions on both platforms. [Remade Car Chase inference](../../tianyi/platforms/MUXI_C500/remade_car_chase/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_car_chase
```

Remade Electrify uses the 15 original image and prompt pairs and produces 49 frames at 832 × 480 and 16 fps. Both platforms score the ten VBench-I2V dimensions on CPU. [Remade Electrify inference](../../tianyi/platforms/MUXI_C500/remade_electrify/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_electrify
```

Remade Painting uses the 15 original image and prompt pairs. The launcher produces 33 frames at 480 × 320 and 8 fps, and the CPU evaluator scores ten VBench-I2V dimensions. [Remade Painting inference](../../tianyi/platforms/MUXI_C500/remade_painting/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_painting
```

Remade Super Saiyan uses the 15 original image and prompt pairs. The launcher produces 33 frames at 480 × 320 and 8 fps, and the CPU evaluator scores ten VBench-I2V dimensions. [Remade Super Saiyan inference](../../tianyi/platforms/MUXI_C500/remade_super_saiyan/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_super_saiyan
```

HuMo conditions each of the 15 image and prompt pairs on the author's demo audio. The CPU evaluator scores all ten dimensions on the 97-frame clips. [HuMo 1.7B inference](../../tianyi/platforms/MUXI_C500/humo_1_7b/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model humo_1_7b
```

LTX-2.3 ICEdit Insight turns each of the 15 reference images into a lossless control video and scores the 17-frame outputs across all ten dimensions. [LTX-2.3 ICEdit Insight inference](../../tianyi/platforms/MUXI_C500/ltx23_iced_insight/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_iced_insight
```

FancyVideo generates 61 frames at 768 × 768 and 25 fps for each of the 15 image and prompt pairs. The evaluator scores all ten dimensions on the allocated C500. [FancyVideo inference](../../tianyi/platforms/MUXI_C500/fancyvideo_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model fancyvideo_i2v
```

[Remade Cakeify on C500](../../tianyi/platforms/MUXI_C500/remade_cakeify/README.md)
uses the scaled FP8 Wan2.1 checkpoint and the 15 original prompts without
an added trigger. Each clip has 33 frames. The ten-dimension CPU mean was
**0.778901** on C500 and **0.778624** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_cakeify
```

[Remade Fantasy Landscapes on C500](../../tianyi/platforms/MUXI_C500/remade_fantasy_landscapes/README.md)
uses the A100 image-to-video adaptation with the original 15 image and prompt
pairs and seeds 42–56. The CPU evaluator checks nine frames per clip and
averages all ten dimensions, including camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_fantasy_landscapes
```

Remade Laughing generates 33 frames at 480 × 480 and 16 fps for each of the 15 image and prompt pairs. The CPU evaluator scores all ten dimensions. [Remade Laughing inference](../../tianyi/platforms/MUXI_C500/remade_laughing/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_laughing
```

Remade Puppy produces 49 frames at 832 × 480 and 16 fps. Both platforms add the same author trigger for inference and score the clips against the 15 original VBench-I2V prompts on CPU. [Remade Puppy inference](../../tianyi/platforms/MUXI_C500/remade_puppy/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_puppy
```

Wan2.1 FusionX VACE FP8 evaluates 53-frame videos at 832 × 480 and 16 fps.
Both launchers encode the WebP frames to H.264 at CRF 23. The aligned benchmark
scores all ten dimensions on CPU. [FusionX VACE inference](../../tianyi/platforms/MUXI_C500/wan21_fusionx_vace_fp8/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fusionx_vace_fp8
```

HunyuanVideo 1.5 Q4_K_S generates 121 frames at 1280 × 720 and 24 fps per condition image. The C500 evaluator uses the CPU VBench judges and reports all ten dimensions. [HunyuanVideo inference](../../tianyi/platforms/MUXI_C500/hunyuan_video15_720p_i2v_q4_k_s/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hunyuan_video15_720p_i2v_q4_k_s
```

LTXV 0.9 Q4_K_M generates 97 frames at 768 × 512 and 24 fps for each reference image. The C500 evaluator scores the same ten VBench-I2V dimensions as A100. [LTXV inference](../../tianyi/platforms/MUXI_C500/ltxv_09_q4_k_m/README.md)

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_09_q4_k_m
~~~

Video-As-Prompt CogVideoX-5B pairs each condition image with the same publisher reference clip and writes 49 frames at 720 × 480 and 16 fps. Both launchers compute the ten VBench-I2V dimensions with TF32 disabled in the judges. [CogVideoX inference](../../tianyi/platforms/MUXI_C500/video_as_prompt_cogvideox_5b/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model video_as_prompt_cogvideox_5b
```

Video-As-Prompt Wan2.1-14B uses the publisher’s fixed motion reference for all 15 condition images and generates 49 frames at 832 × 480 and 16 fps. Both launchers use the same ten VBench-I2V dimensions with TF32 disabled in the judges. [Wan2.1 inference](../../tianyi/platforms/MUXI_C500/video_as_prompt_wan21_14b/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model video_as_prompt_wan21_14b
```

LTXV 0.9.5 Q3_K_S generates 97 frames at 768 × 512 and 24 fps. The evaluator runs the same ten VBench-I2V dimensions on the 15 A100 reference pairs. [LTXV 0.9.5 inference](../../tianyi/platforms/MUXI_C500/ltxv_095_q3_k_s/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_095_q3_k_s
```

LTXV 0.9.6 Distilled Q4_K_M uses eight LCM steps and generates 97 frames at 1216 × 704 and 24 fps. The same ten VBench-I2V dimensions score the 15 A100 reference pairs. [LTXV 0.9.6 inference](../../tianyi/platforms/MUXI_C500/ltxv_096_distilled_q4_k_m/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_096_distilled_q4_k_m
```

LTX-Video 0.9.8 Distilled Q4_K_M uses two sampling stages to generate 97 frames at 1280 × 852 and 24 fps. The C500 launcher generates the same 15 reference pairs and runs the ten VBench-I2V judges on CPU. [LTXV 0.9.8 inference](../../tianyi/platforms/MUXI_C500/ltxv_098_distilled_q4_k_m/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_098_distilled_q4_k_m
```

[LTX-Video 0.9.7 Dev Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/ltxv_097_dev_q4_k_m/README.md) uses the original 15 reference images and prompts, the native Dynamic STG sampler, and the 10 Mbps H.264 output format.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_097_dev_q4_k_m
```

Matrix-Game 3.0 generates 57 frames at 896 × 512 and 17 fps with the INT8 DiT. The evaluator uses the same 15 image/prompt pairs and nine dimensions as A100. [Matrix-Game 3.0 inference](../../tianyi/platforms/MUXI_C500/matrix_game_3/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model matrix_game_3
```

Bullerwins Wan2.2 I2V A14B Q3_K_S uses the 15 fixed public conditions and
checks all 81 decoded frames per clip in the 10-dimension evaluation.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model bullerwins_wan22_i2v_a14b_q3_k_s
```

### HunyuanWorld-Voyager on C500

Voyager uses the 15 frozen images for synthetic planar camera conditioning.
Each scored RGB clip has 45 frames at 576 × 320 and 24 fps. The CPU scorer
averages nine visual dimensions.
[Voyager inference](../../tianyi/platforms/MUXI_C500/hunyuanworld_voyager/README.md)

Capture the FP16 initial noise on A100 and copy the resulting `a100-noise/`
directory to the C500 evaluation output directory.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/voyager" GPU_ID=0 \
  bash scripts/run_a100.sh a100-cu124 python3 -m evaluation.vbench_i2v._voyager_a100_noise
```

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 \
  --model hunyuanworld_voyager --output-dir outputs/voyager
```

Diffusion-As-Shader generates 49 frames per input and uses the same 15
image and prompt pairs on C500 and A100. C500 scores ten dimensions on CPU.
[C500 inference](../../tianyi/platforms/MUXI_C500/diffusion_as_shader/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model diffusion_as_shader
```

### AlayaWorld on C500

Use four C500 render nodes for inference. The benchmark uses the frozen 15
VBench I2V prompts and reference images, with the author's fixed case 1
camera path. The evaluator expects 32 frames per clip and runs all ten VBench
I2V dimensions on C500. [Inference setup](../../tianyi/platforms/MUXI_C500/alayaworld/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model alayaworld
```

### HunyuanVideo I2V Q4_1 on C500

The evaluator checks all 57 frames for each of the 15
A100 reference conditions and runs the ten VBench-I2V dimensions on C500.
[Inference setup](../../tianyi/platforms/MUXI_C500/hunyuan_video_i2v_q4_1/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hunyuan_video_i2v_q4_1
```

### Wan2.1 FLF2V 720p Q3_K_S on C500

The benchmark validates all 49 frames for each of the 15 A100 reference
conditions and computes the ten VBench-I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan21_flf2v_q3_k_s/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_flf2v_q3_k_s
```

### BindWeave 14B on C500

Follow the [BindWeave setup](../../tianyi/platforms/MUXI_C500/bindweave/README.md).
The evaluator uses 15 reference images and seeds 42–56, checks for 81 frames
per clip and averages all ten VBench I2V dimensions on the GPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model bindweave
```

Scoring on each platform gave 0.739270 on A100 and 0.759739 on C500.
Scoring both sets of clips on the same C500 gave 0.759249 and 0.759739.

### Cosmos 7B Video2World FP8 on C500

The scorer checks all 49 frames for each of the 15 A100 reference conditions
and reports the mean of the ten VBench-I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/cosmos_7b_video2world_fp8/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cosmos_7b_video2world_fp8
```

### Wan2.2 Attack Sprite Animation on C500

[Attack Sprite Animation](../../tianyi/platforms/MUXI_C500/wan22_sprite_animation/README.md)
uses the 15 VBench I2V images and prompts without a prompt prefix. The
CPU evaluator checks for 25 frames per video and averages the ten
dimension scores. This score covers the 15 examples only.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_sprite_animation
```

To compare both platforms with the same judges, point `--output-dir` at
the A100 evaluation directory containing `inputs/`, `videos/` and `annotations.json`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_sprite_animation \
    --score-only --output-dir outputs/wan22_sprite_animation/vbench-i2v15
```

### Wan2.2 TI2V 5B Turbo Q3_K_L on C500

The evaluator uses the 15 frozen A100 image and prompt pairs, checks all
121 frames, and scores the ten VBench-I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_ti2v_5b_turbo_q3_k_l/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_ti2v_5b_turbo_q3_k_l
```

### LTX 2.3 10Eros v1 FP8 Split on C500

[10Eros v1 FP8 Split](../../tianyi/platforms/MUXI_C500/ltx_10eros_v1_split/README.md)
generates 33 frames per condition at 576 × 320 and 24 fps. The CPU
evaluator checks all 15 clips and averages the ten VBench I2V dimensions.
To score the A100 clips with the same judges, add `--score-only` and
`--output-dir` pointing to the A100 evaluation directory.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros_v1_split
```

### LTX 2.3 10Eros v1.2 GGUF on C500

[10Eros v1.2 GGUF](../../tianyi/platforms/MUXI_C500/ltx_10eros_v1_2_gguf/README.md)
generates 97 frames per condition at 576 × 320 and 24 fps. The CPU
evaluator checks all 15 clips and averages the ten VBench I2V dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros_v1_2_gguf
```

To score the A100 clips on the same CPU evaluator, set `A100_OUTPUT` to
the directory containing `inputs/`, `videos/` and `annotations.json`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros_v1_2_gguf \
    --score-only --output-dir "$A100_OUTPUT"
```

### LTX 2.3 10Eros v1 GGUF on C500

The evaluator uses the 15 official condition images and scores the 33-frame
clips on CPU across the ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx_10eros_v1_gguf/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros_v1_gguf
```

### Wan2.1 Cyberpunk Realistic on C500

The [Cyberpunk Realistic workflow](../../tianyi/platforms/MUXI_C500/wan21_cyberpunk_realistic/README.md)
generates one 17-frame clip for each of the 15 frozen image and prompt
pairs. The CPU evaluator checks all frames and averages ten dimensions
for `vbench_i2v_macro_mean_10_proxy_17f_1of5`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_cyberpunk_realistic
```

### Wan2.1 I2V 480p Q4_K_M on C500

The evaluator uses the 15 official condition images and scores the 49-frame
clips across the ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan21_i2v_480p_q4_k_m/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_480p_q4_k_m
```

### LTX 2.3 10Eros LoRA on C500

The evaluator checks all 121 frames per clip and averages the ten VBench
I2V scores computed on CPU. [Inference setup](../../tianyi/platforms/MUXI_C500/ltx_10eros/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros
```

### LTX 2.3 Image to Video on C500

The evaluator checks 121 frames per clip across 15 official image and
prompt pairs and averages the ten VBench I2V dimension scores.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_image_to_video/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_image_to_video
```

#### THUDM CogVideoX-5B I2V on C500

CogVideoX-5B generates 49 frames at 720 × 480 and 8 fps from each condition
image. Both launchers score the same ten official VBench I2V dimensions
with TF32 disabled. [Inference setup](../../tianyi/platforms/MUXI_C500/thudm_cogvideox_5b_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model thudm_cogvideox_5b_i2v
```

#### Wan2.1 VACE 1.3B Q4_K_M on C500

The repaired GGUF generates 53-frame clips at 832 × 480 and 16 fps. The
C500 CPU evaluator scores the same 15 condition images and ten VBench I2V
dimensions as the A100 53-frame proxy. [Inference setup](../../tianyi/platforms/MUXI_C500/wan21_vace_1_3b_q4_k_m_repaired/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_vace_1_3b_q4_k_m_repaired
```

#### Wan2.2 Orbit Shot on C500

Orbit Shot generates 81 frames at 16 fps for each of the 15 official
condition images. The CPU evaluator reports all ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_i2v_orbit_shot/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_orbit_shot
```

### Wan2.2 Animate Q6_K on C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/wan22_animate_q6_k/README.md)
generates 15 clips with seeds 42 through 56. Each clip has 33 frames at
480 × 832 and 16 fps. The CPU evaluator averages all ten VBench-I2V
dimensions, including camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_animate_q6_k
```

### Wan2.2 I2V A14B Q6_K on C500

The benchmark generates 81 frames for each of the 15 frozen A100 image and
prompt pairs and scores all ten dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_i2v_a14b_q6_k/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_a14b_q6_k
```

### Remade Arc Shot on C500

The benchmark uses 15 matched reference images, prompts and seeds.
Each clip has 49 frames at 16 fps. The CPU evaluator reports all ten
VBench-I2V dimensions. [Arc Shot inference](../../tianyi/platforms/MUXI_C500/remade_arc_shot/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_arc_shot
```

### Remade Crash Zoom In on C500

The evaluator uses the frozen 15 reference images, prompts and seeds
and checks that each video contains 33 frames. It computes the ten
dimensions of the 15-sample VBench-I2V proxy on CPU.
[Crash Zoom In inference](../../tianyi/platforms/MUXI_C500/remade_crash_zoom_in/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_crash_zoom_in
```

### LTX-2 Eat

LTX-2 Eat generates one 65-frame clip at 512 × 512 and 24 fps for each of the
15 frozen image–prompt pairs. The CPU scorer checks all frames and averages
the ten VBench I2V dimensions. [Inference setup](../../tianyi/platforms/MUXI_C500/ltx2_eat/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_eat
```

### LTX-2 Hydraulic Press

The C500 workflow generates one 121-frame clip at 576 × 320 and 24 fps for
each frozen image–prompt pair. The scorer checks the frame count and averages
the ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx2_hydraulic_press/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_hydraulic_press
```

### LTX-Video 0.9.8 13B Dev on C500

The evaluator uses the same 15 prompts and reference JPEGs as A100.
It checks the 97-frame outputs and averages all ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx_video_098_13b_dev/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_video_098_13b_dev
```

### LTX-Video 0.9.8 13B Distilled on C500

The evaluator uses the same 15 prompts and reference JPEGs as A100
and checks the 97-frame outputs before scoring all ten dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx_video_098_13b_distilled/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_video_098_13b_distilled
```

### LTX-2 IC-LoRA Detailer on C500

The evaluator checks the 33-frame clips for all 15 frozen image–prompt pairs
and averages the ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx2_ic_lora_detailer/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_ic_lora_detailer
```

### VBVR-LTX 2.3 on C500

The evaluator generates 33 frames and an audio track for each of the 15
frozen image–prompt pairs. The CPU scorer checks video coverage and averages
ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/vbvr_ltx23/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vbvr_ltx23
```

### StoryMem on C500

Each of the 15 condition images serves as memory for one independent
17-frame shot. The CPU evaluator averages the ten VBench I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/storymem/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model storymem
```

### LTX-2.3 Dual Character on C500

The [Dual Character workflow](../../tianyi/platforms/MUXI_C500/ltx23_dual_character/README.md)
generates one 33-frame video at 960 × 544 for each of the 15 VBench I2V
conditions. The ten dimensions measure video quality. The images have no
identity labels for evaluating two-character consistency.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_dual_character
```

To score A100 outputs with the same CPU judges, copy `inputs/`, `videos/`
and `annotations.json` to a separate directory and run the command above
with `--score-only --output-dir /path/to/copy`.

### LTX-2.3 Googly Eyes on C500

The [Googly Eyes launcher](../../tianyi/platforms/MUXI_C500/ltx23_googlyeyes/README.md)
turns each of the 15 input images into a 17-frame zoom guide. Use the A100
prompts and seeds 42–56 to generate one video per guide. The CPU scorer
averages ten VBench I2V dimensions against the original images.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_googlyeyes
```

### LTX-2.3 Bodypositivity on C500

The evaluator generates 17-frame zoom-guided clips for the 15 frozen
image–prompt pairs and averages ten CPU VBench I2V scores.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_bodypositivity/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_bodypositivity
```

### Wan 2.2 Scat I2V on C500

The evaluator checks nine frames for each of the 15 frozen image–prompt
pairs and averages the ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_scat_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_scat_i2v
```

### Remade Gun-Shooting on C500

The evaluator checks 33 frames for each of the 15 fixed image/prompt
pairs and scores the ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/remade_gun_shooting/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_gun_shooting
```

### Remade 360 Orbit on C500

The evaluator uses the 15 frozen reference images and original prompts,
checks each 33-frame clip and averages the ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/remade_360_orbit/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_360_orbit
```

### LTX 2.3 Transition LoRA on C500

The evaluator checks the 33-frame clips for the 15 frozen image–prompt pairs
and averages ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_lora_daddy_transition/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_lora_daddy_transition
```

### Singularity LTX-2.3 OmniCine V1 on C500

The [OmniCine V1 workflow](../../tianyi/platforms/MUXI_C500/singularity_ltx23_omnicine/README.md)
uses the 15 VBench I2V images and their original prompts. Each 512 × 896
video has 33 frames. The evaluator averages the ten dimension scores on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model singularity_ltx23_omnicine
```

To score A100 outputs with the same CPU judges, copy `inputs/`, `videos/`
and `annotations.json` to a separate directory and run the command above
with `--score-only --output-dir /path/to/copy`.

### RuneXX LTX-2.3 on C500

The evaluator checks 25 frames for each of the 15 frozen image–prompt pairs
and reports the ten-dimension VBench I2V mean on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_runexx_workflows/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_runexx_workflows
```

### SANA-WM Bidirectional on C500

[SANA-WM](../../tianyi/platforms/MUXI_C500/sana_wm/README.md) uses the same
camera path for all 15 image and prompt pairs. The evaluator checks the
eight refined frames in each clip and reports the mean of ten VBench I2V
dimensions in `vbench_metrics.json`. C500 scores on CPU. For a matched
A100 evaluation, temporarily set `"vbench_i2v_score_device": "cpu"` in
the [A100 configuration](../../tianyi/models/sana_wm/config.json) and
pass `--expected-frames 8` to `evaluation.vbench_i2v.evaluate`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model sana_wm
```

### Self-Forcing 2.1 I2V 1.3B F16 GGUF on C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/self_forcing_21_i2v_f16/README.md)
uses the same 15 VBench I2V inputs and seeds 42–56 as A100. Each clip has
49 frames at 16 fps. The CPU judges report the mean of ten dimensions.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model self_forcing_21_i2v_f16
```

To compare both platforms on the same CPU, copy the A100 evaluation directory
to `outputs/self_forcing_21_i2v_f16/vbench-i2v15` and rescore its `inputs/`,
`videos/` and `annotations.json` with the C500 evaluator.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model self_forcing_21_i2v_f16 \
    --score-only --output-dir outputs/self_forcing_21_i2v_f16/vbench-i2v15
```

### SkyReels V2 VACE Q3_K_S on C500

The evaluation checks each 49-frame clip from the 15 frozen image–prompt pairs
and computes the ten-dimension VBench I2V mean on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/skyreels_v2_vace_q3_k_s/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_vace_q3_k_s
```

[Remade Inflate on C500](../../tianyi/platforms/MUXI_C500/remade_inflate/README.md)
runs the same 15 references as A100 and scores the 33-frame clips on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_inflate
```

[Remade Rotate on C500](../../tianyi/platforms/MUXI_C500/remade_rotate/README.md)
scores 33-frame clips on CPU across ten dimensions. The 15 references,
prompts and seeds match the A100 evaluation.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_rotate
```

To score the A100 clips with the same CPU evaluator, point `--output-dir`
at a copy of the A100 evaluation directory containing the inputs,
annotations and videos.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_rotate \
  --score-only --output-dir outputs/rotate-a100-copy
```

[Remade Explode on C500](../../tianyi/platforms/MUXI_C500/remade_explode/README.md)
scores the same 15 references as A100 on CPU, using 49 frames per clip.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_explode
```

[MAGREF Wan2.1 I2V Q6_K on C500](../../tianyi/platforms/MUXI_C500/magref_wan21_i2v_q6_k/README.md)
generates 17 frames per reference image and prompt. VBench scores all ten
dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model magref_wan21_i2v_q6_k
```

[Remade Crane Up on C500](../../tianyi/platforms/MUXI_C500/remade_crane_up/README.md)
generates 49 frames per reference image and prompt. VBench scores all ten
dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_crane_up
```

[Remade Squish on C500](../../tianyi/platforms/MUXI_C500/remade_squish/README.md)
generates 33 frames per reference image and prompt. VBench scores all ten
dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_squish
```

[Remade Dolly Effect on C500](../../tianyi/platforms/MUXI_C500/remade_dolly_effect/README.md)
generates 33 frames per reference image and prompt. VBench scores all ten
dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_dolly_effect
```

[Remade Muscle on C500](../../tianyi/platforms/MUXI_C500/remade_muscle/README.md)
generates 33 frames per reference image and prompt. VBench scores all ten
dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_muscle
```

[Wan2.1 FusionX VACE Q6_K on C500](../../tianyi/platforms/MUXI_C500/wan21_fusionx_vace_q6_k/README.md)
generates 49 frames for each of the 15 VBench reference images and
prompts. The ten-dimension proxy is scored on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fusionx_vace_q6_k
```

[Wan2.1 I2V FusionX Q6_K on C500](../../tianyi/platforms/MUXI_C500/wan21_i2v_fusionx_q6_k/README.md)
uses all 15 image and prompt pairs with seeds 42–56. Each video has 121
frames at 1024 × 576 and 24 fps. The CPU evaluator averages ten VBench
dimensions, including camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_fusionx_q6_k
```

To compare both platforms on CPU, copy the A100 `vbench-i2v15` run with
`inputs/`, `videos/` and `annotations.json` into the model’s output directory.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_fusionx_q6_k \
  --score-only --output-dir outputs/wan21_i2v_fusionx_q6_k/vbench-i2v15
```

[LTX-2 Squish on C500](../../tianyi/platforms/MUXI_C500/ltx2_squish/README.md)
generates 65 frames for each of the 15 VBench reference images and
prompts. VBench scores all ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_squish
```

Pusa Wan2.2 V1 generates 49 frames at 256 × 256 and 24 fps for each of
the same 15 image–prompt pairs as A100. The ten VBench I2V judges run on
CPU. With matching video encoding, the mean was **0.82828** on C500 and
**0.85186** on A100. [Pusa inference](../../tianyi/platforms/MUXI_C500/pusa_wan22_v1/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model pusa_wan22_v1
```

### LiveTalk 1.3B on MetaX C500

Run `python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model livetalk`
with the [LiveTalk C500 environment](../../tianyi/platforms/MUXI_C500/livetalk/).
The evaluator downloads the shared VBench subset and the author's audio,
generates 81 frames per case, and scores the 15 videos on CPU. The shared
CPU replay scored **0.72230** on C500 and **0.72457** on A100.

[Remade Kissing](../../tianyi/platforms/MUXI_C500/remade_kissing/) uses
the same fifteen image and caption pairs and seeds 42–56 on both platforms.
The frozen captions omit the adapter trigger. The ten-dimension mean was
**0.82204** on C500 and **0.82119** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_kissing
```

[LightX2V Wan2.1 I2V 720p Step and CFG Distill](../../tianyi/platforms/MUXI_C500/wan21_lightx2v_720p_step_cfg_distill/)
uses the nine-frame Q3_K_S proxy. FFV1 preserves the decoded video pixels
for scoring. Replaying both sets of videos with the same CPU scorer gave
**0.717991** on C500 and **0.716846** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_lightx2v_720p_step_cfg_distill
```

[Wan2.2 I2V Arcshot](../../tianyi/platforms/MUXI_C500/wan22_i2v_arcshot/)
evaluates the high-noise Arcshot adapter at strength 0.8 on 15 frozen
image and prompt pairs. With matching x264 CRF 18 encoding, the shared CPU
evaluator gave **0.848404** on C500 and **0.848650** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_arcshot
```

### Wan 2.2 I2Pee V4 on C500

The evaluator generates 81 frames per clip at 480 × 832 and 16 fps from the
15 frozen reference images and prompts, then scores all ten VBench I2V
dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan22_i2pee_v4/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2pee_v4
```

### LingBot 1.3B on C500

The experimental image-conditioned workflow generates 41 frames per clip at
832 × 480 and 24 fps. The evaluator uses the 15 frozen pairs and scores the
ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/lingbot_13b_comfy/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_13b_comfy
```

### LingBot World V2 14B Causal Fast Diffusers on C500

The [four-card launcher](../../tianyi/platforms/MUXI_C500/lingbot_world_v2_causal_fast_diffusers/README.md)
generates 61 frames for each of the 15 frozen pairs. The CPU scorer averages
nine dimensions. Camera motion is excluded because the shared Example 03
trajectory turns opposite to the left-pan prompts.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_v2_causal_fast_diffusers
```

### LingBot World V2 14B Q6_K on C500

The evaluator uses 15 frozen reference images and prompts. It checks 21
frames per clip and reports the ten VBench I2V dimensions on CPU. The
workflow uses a fixed forward-and-hold camera path for all prompts.
[Inference setup](../../tianyi/platforms/MUXI_C500/lingbot_world_v2_comfy/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_v2_comfy
```

### Remade Jungle on C500

The evaluator checks 17 frames for each of the 15 fixed image/prompt
pairs and scores the ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/remade_jungle/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_jungle
```

### LTX-2 LoRA TEAR on C500

The evaluator generates 65 frames at 512 × 512 and 24 fps for each of the 15
frozen reference images and prompts. It reports the ten-dimension VBench I2V
mean on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx2_lora_tear/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_lora_tear
```

[Wan2.1 Fun InP 14B Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/wan21_fun_inp_14b_q4_k_m/README.md)
animates the 15 reference images at 16 fps. The CPU evaluator reports
`vbench_i2v_macro_mean_10_proxy_49f_1of5` for this 49-frame variant,
one of the five available quantizations.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fun_inp_14b_q4_k_m
```

To compare A100 and C500 with the same CPU judges, put each run's
`inputs/`, `videos/` and `annotations.json` in a fresh directory and run
this from the A100 checkout.

```sh
for run in a100 c500; do
    TIANYI_OUTPUT_DIR="$PWD/outputs/wan21_fun_inp_14b_q4_k_m/$run" \
        bash scripts/run_a100.sh a100-cu117-vbench-cpu \
        python -m evaluation.vbench_i2v._score --device cpu --expected-frames 49 \
        --metric-name vbench_i2v_macro_mean_10_proxy_49f_1of5
done
```

[ChronoEdit 14B Q3_K_S on C500](../../tianyi/platforms/MUXI_C500/chronoedit_14b_q3_k_s/README.md)
uses the 15 frozen VBench-I2V image and prompt pairs. The CPU scorer
evaluates the five-frame clips at 5 fps.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model chronoedit_14b_q3_k_s
```

[10Eros v1.4 INT8 ConvRot on C500](../../tianyi/platforms/MUXI_C500/ltx23_10eros_int8_convrot/README.md)
uses the 15 frozen image and prompt pairs with seeds 42–56. The CPU
evaluator checks all 65 frames per clip and averages the ten VBench-I2V
dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_10eros_int8_convrot
```

### Wan2.2 I2V Seko V1 on C500

The evaluator uses the same 15 reference images and seeds as A100, checks
81 frames per clip and reports the mean across ten VBench I2V dimensions
on CPU. [Inference setup](../../tianyi/platforms/MUXI_C500/wan22_i2v_seko_v1/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_seko_v1
```

### Pusa V1 on C500

The evaluator uses 15 frozen image–prompt pairs, verifies that each video
has 49 frames and averages ten VBench I2V dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/pusa_v1/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model pusa_v1
```

### StableAnimator on C500

StableAnimator uses the same 16 case-1 pose maps for each of the 15 reference
images. The model uses FPS conditioning 7 and writes 16 frames at 8 fps.
VBench scores all ten dimensions on CPU with the original annotations.
[Inference setup](../../tianyi/platforms/MUXI_C500/stable_animator/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_animator
```

To compare both sets of clips with one CPU environment, run the following
from the A100 checkout with both output directories available.

```bash
for run in vbench-i2v15 vbench-i2v15-muxic500; do
    TIANYI_OUTPUT_DIR="$PWD/outputs/stable_animator/$run" \
        bash scripts/run_a100.sh a100-cu117-vbench-cpu \
        python -m evaluation.vbench_i2v._score --device cpu --expected-frames 16
done
```

### Calcuis LTX-Video 0.9.7 Distilled BF16 on C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/calcuis_ltxv_097_distilled_bf16/README.md)
uses the same 15 VBench I2V inputs and seeds 42–56 as A100. Each clip has
49 frames at 24 fps. The CPU judges report the mean of ten dimensions.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model calcuis_ltxv_097_distilled_bf16
```

To compare both platforms on the same CPU, copy the A100 evaluation directory
to `outputs/calcuis_ltxv_097_distilled_bf16/vbench-i2v15` and rescore its `inputs/`,
`videos/` and `annotations.json` with the C500 evaluator.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model calcuis_ltxv_097_distilled_bf16 \
    --score-only --output-dir outputs/calcuis_ltxv_097_distilled_bf16/vbench-i2v15
```

### LTXV 0.9.7 Distilled Q4_K_M on C500

The [C500 workflow](../../tianyi/platforms/MUXI_C500/ltxv_097_distilled_q4_k_m/README.md)
generates a 97-frame clip for each of the 15 image and prompt pairs.
VBench averages ten I2V dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_097_distilled_q4_k_m
```

For a direct comparison, generate the A100 clips with the same FFmpeg 4.4.2
encoder as C500. Both runs use libx264 at 24 fps and CRF 18.

```bash
(
    export TIANYI_OUTPUT_DIR="$PWD/outputs/ltxv_097_distilled_q4_k_m/vbench-i2v15"
    mkdir -p "$TIANYI_OUTPUT_DIR"
    bash scripts/run_a100.sh a100-cu117-vbench-cpu python -m evaluation.vbench_i2v._dataset
    bash scripts/run_a100.sh a100-cu124-ltx-gguf-ffmpeg44 bash -c \
        'PATH=/opt/tianyi/ffmpeg44/bin:$PATH python -m tianyi.models.ltxv_097_distilled_q4_k_m.infer --requests /outputs/requests.jsonl'
)
```

With both output directories in the A100 checkout, score the clips in the
same CPU environment.

```bash
for run in vbench-i2v15 vbench-i2v15-muxic500; do
    TIANYI_OUTPUT_DIR="$PWD/outputs/ltxv_097_distilled_q4_k_m/$run" \
        bash scripts/run_a100.sh a100-cu117-vbench-cpu \
        python -m evaluation.vbench_i2v._score --device cpu --expected-frames 97
done
```

### I2VGen-XL on MetaX C500

[I2VGen-XL](../../tianyi/platforms/MUXI_C500/i2vgen_xl/README.md) resizes each of the 15 RGB inputs to 448 × 256 with bicubic interpolation. The C500 evaluation generates 16 frames per input at 8 fps and scores all ten VBench I2V dimensions on the CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model i2vgen_xl
```

[Wan2.2 Fun 5B Control on C500](../../tianyi/platforms/MUXI_C500/wan22_fun_5b_control/README.md)
pairs the same pose clip with each of the 15 reference images. Generation uses device seeds 42–56. VBench scores the 121-frame clips on CPU across ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_fun_5b_control
```

[CogVideoX-Fun 2B InP on C500](../../tianyi/platforms/MUXI_C500/cogvideox_fun_2b_inp/README.md)
uses the 15 reference images as first frames and device seeds 42–56. VBench scores each 49-frame clip on CPU and includes camera motion in the ten-dimension mean.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cogvideox_fun_2b_inp
```

[CogVideoX1.5-5B I2V on C500](../../tianyi/platforms/MUXI_C500/zai_cogvideox_15_5b_i2v/README.md)
uses all 15 reference images at their original resolution and device seeds 42–56. The CPU scorer checks 81 frames per video and averages ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model zai_cogvideox_15_5b_i2v
```

[DreamX-World-5B-Cam on C500](../../tianyi/platforms/MUXI_C500/dreamx_world_5b_cam/README.md)
uses the `wk` camera action at speed 6 for all 15 pairs. Each clip contains 33 frames at 640 × 352 and 16 fps. The CPU evaluator averages the ten VBench I2V dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model dreamx_world_5b_cam
```

### LTX-2 Cakeify on MetaX C500

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_cakeify
```

This runs [Cakeify](../../tianyi/platforms/MUXI_C500/ltx2_cakeify/README.md)
on the 15 frozen image–prompt pairs with seeds 42–56. Each clip has 121 frames
at 576 × 320 and 24 fps. The ten VBench dimensions cover 65 clip assignments.
Their unweighted mean was **0.743102** on C500 and **0.762650** on A100.

[AnimateLCM-I2V on C500](../../tianyi/platforms/MUXI_C500/animatelcm_i2v/README.md)
generates all 15 clips in order with four LCM steps and guidance 1.
The CPU judges score 65 assignments across ten dimensions. The mean was
0.696789 on C500 and 0.696766 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model animatelcm_i2v
```

[Wan2.1 Camera Push-In on C500](../../tianyi/platforms/MUXI_C500/wan21_motion_camera_push_in/README.md)
uses 15 reference images and CPU seeds 42–56. The CPU judges score 65
assignments across ten dimensions. The mean was 0.870907 on C500 and
0.870819 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_motion_camera_push_in
```

### LTX-2 Inflate It on C500

[Inflate It](../../tianyi/platforms/MUXI_C500/ltx2_inflate/README.md)
uses the same 15 image and prompt pairs as A100. The CPU scorer evaluates
65 clip and dimension pairs and averages the 10 dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_inflate
```

The overall mean was **0.81991** on C500 and **0.80033** on A100.
Camera motion scored 0.6 and 0.4 respectively across five clips.

[Matrix Shot on C500](../../tianyi/platforms/MUXI_C500/remade_matrix_shot/README.md)
uses the 15 original VBench-I2V images, prompts and seeds. The CPU scorer
checks 33 frames per clip and averages ten dimensions. C500 scored 0.76591
and A100 scored 0.76678. Both scored 0.4 on camera motion.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_matrix_shot
```

### Wan2.2 I2V A14B Lightning on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/wan22_i2v_lightning_a14b/README.md#inference)
to build the shared image and select one card. The evaluator downloads the
same 15 VBench images and prompts used on A100 and uses seeds 42–56.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_lightning_a14b
```

The CPU evaluator checks for 81 frames per clip and averages ten dimension
scores. The recorded mean was 0.833124 on A100 and 0.813870 on C500.

### Wan2.2 I2V INT8 W8A8 on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/wan22_i2v_int8_w8a8/README.md) for the shared image and checkpoint access.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_int8_w8a8
```

The evaluator downloads the VBench reference images, pairs them with the 15 fixed prompts and seeds 42–56, and checks for 17 frames per clip. It averages the ten dimension scores on CPU and saves the results in `outputs/wan22_i2v_int8_w8a8/vbench-i2v15-muxic500/`.

### Remade Robot Face Reveal on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/remade_robot_face_reveal/README.md) to build the image and select a card.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_robot_face_reveal
```

The evaluator generates 33 frames for each of the 15 fixed image and prompt pairs, using seeds 42–56. Both platforms use the default VBench precision settings for all ten dimensions. Clips and metrics are saved in `outputs/remade_robot_face_reveal/vbench-i2v15-muxic500/`.

### LingBot World Base Cam NF4 on MetaX C500

Prepare the [shared image and noise table](../../tianyi/platforms/MUXI_C500/lingbot_world_base_cam_nf4/README.md) before running the benchmark.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_base_cam_nf4
```

The evaluator pairs the 15 reference images with their prompts and seeds 42–56. It checks all 81 frames per clip and scores the ten dimensions on CPU. Clips and metrics are saved in `outputs/lingbot_world_base_cam_nf4/vbench-i2v15-muxic500/`.

### HunyuanVideo-I2V on MetaX C500

[HunyuanVideo-I2V](../../tianyi/platforms/MUXI_C500/hunyuan_video_i2v/README.md) uses the same 33-frame subset as A100. Each of the 15 square reference images produces a 960 × 960 clip at 24 fps. The evaluator scores the clips on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hunyuan_video_i2v
```

The mean across ten dimensions was **0.75254** on C500 and **0.75318** on A100.

### HY-OmniWeaving on MetaX C500

[HY-OmniWeaving](../../tianyi/platforms/MUXI_C500/hy_omniweaving/README.md) generates an 81-frame clip for each of the 15 reference images. The image determines the output aspect ratio, so the square inputs produce 640 × 640 frames at 16 fps.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hy_omniweaving
```

The CPU scorer averaged **0.82853** across ten dimensions on C500. The A100 reference was **0.80917**.

### VBVR-Wan2.2 on C500

The evaluator requests 96 frames for each of the 15 official image–prompt
pairs. It checks all 97 decoded frames per clip and averages the ten
VBench I2V dimension scores on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/vbvr_wan22/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vbvr_wan22
```

### Zai CogVideoX-5B I2V on C500

Each of the 15 source images goes to the pipeline at its original resolution.
The CPU scorer checks for 49 frames per video and averages the ten VBench
I2V dimension scores.
[Inference setup](../../tianyi/platforms/MUXI_C500/zai_cogvideox_5b_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model zai_cogvideox_5b_i2v
```

### Sulphur 2 Base GGUF I2V on C500

Generate 15 clips with first-stage seeds 42 through 56 and refinement seed 42. Each clip has 241 frames at 24 fps. Clip 003 is 960 × 960 and the other 14 are 1024 × 1024. Score the full clips on CPU across the ten assigned VBench-I2V dimensions.
[Inference setup](../../tianyi/platforms/MUXI_C500/sulphur_2_base_gguf_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model sulphur_2_base_gguf_i2v
```

### Wan2.1 I2V 14B 480P on C500

Use the [single-card setup](../../tianyi/platforms/MUXI_C500/wan21_i2v_14b_480p/README.md)
to generate 15 clips with CPU seeds 42–56. Each clip contains 81 frames
at 624 × 624 and 16 fps. The CPU scorer combines 65 judgments into ten
dimension scores and reports their mean.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_14b_480p
```

### Wan2.1 I2V 14B 720P on C500

Generate 15 clips with CPU seeds 42 through 56. The aspect-ratio rule maps each square reference to 960 × 960. Score all 81 frames per video at 16 fps across the ten assigned dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan21_i2v_14b_720p/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_14b_720p
```

### Wan2.1 VACE 1.3B on C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/wan21_vace_1_3b/README.md).
Each of the 15 VBench images supplies the first frame. The last frame is
the same for every clip. Both platforms use seeds 42–56 and score all ten
dimensions on GPU, including camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_vace_1_3b
```

The 81-frame clips scored **0.726893** on C500 and **0.724739** on A100.
Scoring the same A100 clips on C500 gave **0.744710**. The camera motion
judge changed its prediction for clip 013.

### Wan2.1 VACE 14B on C500

Pass each of the 15 RGB images as a single reference with CPU seeds 42 through 56. Score all 81 frames of each 832 × 480 clip at 16 fps across the ten assigned dimensions on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/wan21_vace_14b/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_vace_14b
```

### Wan2.1 I2V 720p Q3_K_S on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/wan21_i2v_720p_q3_k_s/README.md)
and run the command below from the repository root. Each of the 15 clips has
49 frames at 16 fps. VBench scores each dimension on its designated subset.
The ten-dimension mean was **0.832830** on C500 and **0.833193** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_720p_q3_k_s
```

### Yume-5B-720P on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/yume_5b_720p/README.md) to build the shared image and select a card. The evaluator uses the 15 A100 image and prompt pairs with seeds 42 through 56. It checks for 29 exported frames per clip and scores all ten dimensions on CPU.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model yume_5b_720p
~~~

### Yume-I2V-540P on MetaX C500

Follow the [three-card setup](../../tianyi/platforms/MUXI_C500/yume_i2v_540p/README.md#inference).
The evaluator downloads the same 15 image and prompt pairs as on A100,
uses seeds 42–56 and checks for 32 frames per clip. C500 scores all ten
dimensions on CPU. The mean was 0.806982 on A100 and 0.807186 on C500.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model yume_i2v_540p
~~~

### FlexiAct on MetaX C500

Build the shared image and select a card using the [FlexiAct instructions](../../tianyi/platforms/MUXI_C500/flexiact/README.md). The evaluator downloads the 15 image and prompt pairs and applies the rotate action with seeds 42 through 56. It scores the 49-frame videos on CPU across all ten dimensions, including camera motion.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model flexiact
~~~

### StableAvatar on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/stable_avatar/README.md) to build the image and select a card. The evaluator downloads the 15 A100 image and prompt pairs and the author's case-1 audio. It uses the same 54,400 mono samples at 16 kHz for each pair, with generator seeds 42 through 56. Each 81-frame denoising window contributes to an 85-frame clip. The reported score averages ten visual dimensions on CPU.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_avatar
~~~

[DreamX-World-5B on C500](../../tianyi/platforms/MUXI_C500/dreamx_world_5b/README.md)
uses the same forward camera path for all 15 clips. Each clip has 33 frames at
1280 × 704 and 16 fps. Place the shared A100 rounding table in `outputs/`
before running inference and CPU scoring.

```sh
TIANYI_ASSET_DIR="$PWD/outputs" python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model dreamx_world_5b
```

### Aisha Wan 2.2 Wideview on MetaX C500

Follow the [Wideview setup](../../tianyi/platforms/MUXI_C500/aisha_wan22_wideview/README.md#inference).
The runner uses seeds 42–56 and generates one 17-frame video per image.
The CPU judges report the mean of the ten VBench I2V dimensions in
`outputs/aisha_wan22_wideview/vbench-i2v15-muxic500/vbench_metrics.json`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model aisha_wan22_wideview
```

### LingBot World Base Cam on MetaX C500

The [Base Cam runner](../../tianyi/platforms/MUXI_C500/lingbot_world_base_cam/README.md)
uses two cards for each of the 15 image and prompt pairs. It generates
161 frames at 16 fps with seeds 42–56 and no camera trajectory. The
evaluator computes the mean of ten VBench I2V dimension scores on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_base_cam
```

The [A100 evaluation](../../tianyi/models/lingbot_world_base_cam/README.md)
uses GPU judges. To compare both sets of videos with the same CPU judges,
place the A100 run's `inputs/`, `videos/` and `annotations.json` in a separate
directory on the C500 host. Keep the original GPU scores in the A100 run
directory.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_base_cam \
  --score-only --output-dir outputs/lingbot_world_base_cam/a100-clips
```

### Wan2.1-Fun-14B-InP on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/wan21_fun_14b_inp/README.md)
generates one 49-frame clip per input at 640 × 384 and 16 fps. This
image-to-video proxy uses 15 pairs and seeds 42–56. Each of the ten
dimensions contributes equally to the mean. The archived scores were
0.767792 on C500 and 0.807915 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fun_14b_inp
```

### Cosmos Predict2 2B Video2World on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/cosmos_predict2_2b_i2v/README.md)
to enable downloads. Both platforms submit all 15 fixtures and require
a native refusal for fixture 014 at seed 56. The C500 CPU scorer checks
93 frames per video and averages the ten dimension scores over the
14 accepted clips. Camera motion has four samples.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cosmos_predict2_2b_i2v
```

### Aisha Wan 2.2 Nursing on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/aisha_wan22_nursing/README.md#inference).
The runner uses both noise adapters and seeds 42–56 for the 15 reference
images. The CPU judges score the 17-frame clips and save the ten dimension
scores in `outputs/aisha_wan22_nursing/vbench-i2v15-muxic500/vbench_metrics.json`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model aisha_wan22_nursing
```

### Aisha Wan 2.2 Doggy Style on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/aisha_wan22_doggy_style/README.md#inference).
The runner uses both noise adapters and seeds 42–56 for the 15 reference
images. The CPU judges score the 17-frame clips and save the ten dimension
scores in `outputs/aisha_wan22_doggy_style/vbench-i2v15-muxic500/vbench_metrics.json`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model aisha_wan22_doggy_style
```

### Cosmos Predict2 14B Video2World on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/cosmos_predict2_14b_i2v/README.md#inference)
to enable the gated model and guardrail downloads. The A100 guardrail
refused fixture 014. C500 generates only fixtures 000–013 and scores
the 14 videos across ten dimensions on CPU. Each clip must have 93 frames.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cosmos_predict2_14b_i2v
```

### Wan-Dancer 14B on MetaX C500

Use the [two-card setup](../../tianyi/platforms/MUXI_C500/wan_dancer/README.md)
to animate the 15 reference images with seeds 42–56 and the same music.
The CPU evaluator checks 144 frames per clip and averages ten dimensions.
The mean was **0.679606** on C500 and **0.659116** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan_dancer
```

### StepVideo TI2V on MetaX C500

Follow the [four-card setup](../../tianyi/platforms/MUXI_C500/stepvideo_ti2v/README.md)
to generate 15 videos with the native VAE image encoder. VBench checks 102
frames per clip and scores all ten dimensions on CPU. The mean was
**0.803238** on C500 and **0.818330** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stepvideo_ti2v
```

### Wan2.1 I2V Step Distill on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/wan21_i2v_lightx2v_distill/README.md#inference).
The runner uses seeds 42–56 for 15 image and prompt pairs. Each clip
contains 81 frames at 16 fps. VBench averages all ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_lightx2v_distill
```

### LTX-2.3 Character Storyboard on MetaX C500

Prepare the noise table as described in the [inference guide](../../tianyi/platforms/MUXI_C500/ltx23_character_storyboard/README.md#inference).
This evaluation uses one reference image for each of the 15 prompts.
It scores ten VBench dimensions on the C500 and checks for 97 frames per
video. The single-image protocol does not measure consistency across
multiple references.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_character_storyboard
```

### JoyVASA on MetaX C500

[JoyVASA](../../tianyi/platforms/MUXI_C500/joyvasa/README.md) uses the authors' speech clip and the 15 VBench reference images. The evaluator downloads the images, generates 321 frames per clip at 512 × 512 and 25 fps, then scores the ten VBench dimensions on CPU. The archived mean was 0.718859 on C500 and 0.739025 on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model joyvasa
```

### Model Hub SVD-XT on MetaX C500

Follow the [SVD-XT setup](../../tianyi/platforms/MUXI_C500/model_hub_svd_xt/README.md#inference).
The C500 runner generates 15 image-conditioned clips. The CPU judges check
all 25 frames per clip and score the dimensions assigned to each image.
The ten-dimension mean was 0.843525 on C500 and 0.823852 on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model model_hub_svd_xt
```

### Drbaph LTX-2.3 FP8 on MetaX C500

Use the [Drbaph inference setup](../../tianyi/platforms/MUXI_C500/drbaph_ltx23_fp8/README.md#inference).
The first stage uses seeds 42–56 for the 15 reference images. The refinement
stage always uses seed 42. CPU scoring checks 121 frames per clip and
averages ten dimension scores. C500 scored 0.827464 and A100 scored 0.827548.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model drbaph_ltx23_fp8
```

### LingBot World V2 Causal Fast on MetaX C500

Follow the [single-card setup](../../tianyi/platforms/MUXI_C500/lingbot_world_v2_causal_fast/README.md#inference).
The runner uses seeds 42–56 and enables the model's offload flag only for
the first clip. Each square input produces 61 frames at 624 × 624 and 16 fps.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_v2_causal_fast
```

Example 03 turns opposite to the five left-pan labels. Both platforms exclude
camera motion and average the other nine dimension scores over 60 judgments.
The CPU evaluation reported `vbench_i2v_macro_mean_9_proxy` of 0.870638
on C500 and 0.870809 on A100.

### LTX-Video 0.9 2B BF16 on MetaX C500

Follow the [single-card setup](../../tianyi/platforms/MUXI_C500/ltx_video_quants_bf16/README.md#inference).
Both platforms use seeds 42–56 for the 15 image–prompt pairs and generate
97 frames per clip. The CPU scorer averages ten dimension scores. This
97-frame proxy for the 16-frame benchmark scored 0.722296 on C500 and
0.719724 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_video_quants_bf16
```

## Cinemo on MetaX C500

Follow the [Cinemo setup](../../tianyi/platforms/MUXI_C500/cinemo/README.md#inference).
The evaluator generates 15 clips on C500, checks for 16 frames per clip and
runs the ten VBench-I2V judges on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cinemo
```
