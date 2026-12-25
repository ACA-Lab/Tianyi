# ImgEdit Judge on the fixed 50-image subset

## A100

```bash
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_2511_fp8
```

The command retrieves the public benchmark archive, generates one image per instruction, and scores each edited image together with its source. The fixed single-turn subset covers nine edit categories. Sample order is frozen in [samples.json](samples.json), with seed 42 for the first image and one increment per position. Inputs, requests, edited images, raw Judge responses and metrics are saved in `outputs/<model>/imgedit50/`. [Pinned benchmark and Judge](https://huggingface.co/datasets/sysuyy/ImgEdit/tree/f8de753484a2b6bd37f135fd20d308b66b09a523)

The Judge is the authors' Qwen2.5-VL checkpoint from the dataset's `ImgEdit_Judge` directory. It uses FlashAttention 2, bfloat16, greedy decoding and at most 2,048 new tokens. The rubric for each category comes from the public archive. Two response-format additions reproduce the frozen prompts used for the historical scores.

Each response must contain all three named integer ratings from 1 to 5. Their mean is rounded to two decimals for each example. The dataset score averages those rounded means, rounds to two decimals and divides by five. An ordering violation is recorded whenever rating two or three exceeds rating one under a rubric that requests this constraint. The raw ratings are retained. If the three required scores cannot be parsed, the response is recorded and the run stops without publishing a final score.

For a model-specific protocol on these 50 images, the model directory can include `imgedit_instructions.json`. Its entries bind each source ID to the archived instruction and rubric category used by both inference and scoring. The model README identifies the protocol and its score.

## MUXI C500

Build the C500 image and set `MUXI_RENDER_DEVICE` as shown in the [White-box Cartoonizer setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md).

When the Judge uses automatic device placement, it sees only the cards
mounted by the launcher.

By default, most models run all stages on C500. For models evaluated
with the A100 Judge, follow the separate generation and scoring commands
in the model README to reproduce the reported comparison.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model whitebox_cartoonizer
python3 evaluation/imgedit/evaluate_MUXIC500.py --model stablesr_turbo
```

Run the same benchmark for the fixed-style AnimeBackgroundGAN models.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model anime_background_gan_hosoda
python3 evaluation/imgedit/evaluate_MUXIC500.py --model anime_background_gan_miyazaki
python3 evaluation/imgedit/evaluate_MUXIC500.py --model anime_background_gan_shinkai
```

These models use the same 50 samples and Judge protocol. Requests, generated images, raw scores, and metrics are saved in `outputs/<model>/imgedit50_muxic500/`.

To repeat the paired Hosoda comparison, prepare the requests and generate the edits
on C500. On the A100 host, score that output directory with the same Judge image used
for the A100 model outputs.

```sh
# C500 host
python3 -m evaluation.imgedit.evaluate_MUXIC500 \
  --model anime_background_gan_hosoda --phase prepare --output-dir /path/to/hosoda
python3 -m evaluation.imgedit.evaluate_MUXIC500 \
  --model anime_background_gan_hosoda --phase generate --output-dir /path/to/hosoda

# A100 host, with the generated output directory available locally
TIANYI_OUTPUT_DIR=/path/to/hosoda bash scripts/run_a100.sh \
  a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```

For instruction-guided editing with [Radames InstructPix2Pix on C500](../../tianyi/platforms/MUXI_C500/radames_instruct_pix2pix/README.md), use:

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model radames_instruct_pix2pix
```

For [Stable Diffusion 2 inpainting on C500](../../tianyi/platforms/MUXI_C500/sd2_inpainting/README.md), inference uses a full-frame mask on the same source images.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sd2_inpainting
```

Run [SD-Turbo on C500](../../tianyi/platforms/MUXI_C500/sd_turbo_img2img/README.md) on the same source images and instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sd_turbo_img2img
```

[RealVisXL V4.0 Inpainting on C500](../../tianyi/platforms/MUXI_C500/realvisxl_v4_inpainting/README.md) uses a white mask at 768 × 768 and the A100 negative prompt.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model realvisxl_v4_inpainting
```

[DreamShaper 8 Inpainting on C500](../../tianyi/platforms/MUXI_C500/dreamshaper_8_inpainting/README.md) uses a full-frame mask and 25 DEIS steps at 512 × 512.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamshaper_8_inpainting
```

[SDXL 1.0 Inpainting on C500](../../tianyi/platforms/MUXI_C500/sdxl_inpainting_0_1/README.md) uses a full-frame mask at 1024 × 1024 and strength 0.99.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_inpainting_0_1
```

[Qwen Image Edit InStyle on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_instyle/README.md) crops each source at (875, 400, 2015, 1570) and resizes the crop to 512 × 512. The Judge sees the original image and instruction for all 50 edits, including the five whose crops are black.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_instyle
```

[Watermark Remover with FLUX.1 Kontext on C500](../../tianyi/platforms/MUXI_C500/watermark_remover_kontext_lora/README.md) uses each source image’s dimensions, 28 steps and guidance 2.5. ImgEdit Judge scores all 50 edits against the original instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model watermark_remover_kontext_lora
```

[Stable Diffusion 1.5 Inpainting on C500](../../tianyi/platforms/MUXI_C500/sd15_inpainting/README.md) edits the full image with 50 DDIM steps at 512 × 512, guidance 7.5 and strength 1.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd15_inpainting
```

[Benjamin Paine SD 1.5 Inpainting on C500](../../tianyi/platforms/MUXI_C500/benjamin_paine_sd15_inpainting/README.md) uses DDIM and a white mask over the entire 512 × 512 image.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model benjamin_paine_sd15_inpainting
```

[SDXL-Turbo image-to-image on C500](../../tianyi/platforms/MUXI_C500/sdxl_turbo_img2img/README.md) uses 512 × 512 inputs and two steps at strength 0.5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_turbo_img2img
```

[Kolors Inpainting on C500](../../tianyi/platforms/MUXI_C500/kolors_inpainting/README.md)
checks the predicted background mask against the 50 frozen pixel digests.
The Judge sees the original image and instruction alongside the edit.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kolors_inpainting
```

[Kolors image-to-image on C500](../../tianyi/platforms/MUXI_C500/kolors_img2img/README.md)
uses the original RGB input, strength 0.3 and 50 requested Euler steps at guidance 5.0.
ImgEdit Judge scores all 50 edits with the same slow image processor as A100,
BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kolors_img2img
```

[SDXL InstructPix2Pix 768](../../tianyi/platforms/MUXI_C500/sdxl_instructpix2pix_768/README.md)
edits the 50 images at 768 × 768 with device seeds 42–91.
The Judge uses the slow image processor from Transformers 4.51.3,
BF16 and FlashAttention 2.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_instructpix2pix_768
```

Run [FLUX.1 Fill Dev on C500](../../tianyi/platforms/MUXI_C500/flux1_fill_dev/README.md) with a full-frame mask on the same subset.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux1_fill_dev
```

[ControlNet 1.1 Tile on C500](../../tianyi/platforms/MUXI_C500/controlnet_sd15_tile/README.md)
uses one source image for both the initial latent and the ControlNet condition.
On 50 edits the normalized ImgEdit Judge scores were **0.550** on C500 and
**0.532** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_sd15_tile
```

[SD 1.5 Brightness ControlNet on C500](../../tianyi/platforms/MUXI_C500/sd15_brightness_controlnet/README.md)
uses the original image in grayscale and runs 20 UniPC steps using CPU seeds 42–91.
ImgEdit Judge scores all 50 edits with the same slow image processor as A100,
BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd15_brightness_controlnet
```

[ControlNet 1.1 InstructPix2Pix on C500](../../tianyi/platforms/MUXI_C500/controlnet_sd15_instructpix2pix/README.md) conditions on the complete 512 × 512 RGB image. ImgEdit Judge scores all 50 edits with the same slow image processor as A100, BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_sd15_instructpix2pix
```

[ControlNet 1.1 Inpaint on C500](../../tianyi/platforms/MUXI_C500/controlnet_sd15_inpaint/README.md)
uses a full-frame mask for each of the 50 inputs. ImgEdit Judge compares
the original image and the 512 × 512 edit against the instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_sd15_inpaint
```

[Dreamer SDXL ControlNet Inpaint on C500](../../tianyi/platforms/MUXI_C500/dreamer_sdxl_controlnet_inpaint/README.md) passes each original RGB image to ControlNet and generates a 768 × 1280 edit in 30 Euler steps. On the same 50 cases, ImgEdit Judge running on C500 scored the C500 edits **0.496** and the A100 edits **0.520**.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamer_sdxl_controlnet_inpaint
```

[LCM-LoRA for SD1.5 on C500](../../tianyi/platforms/MUXI_C500/lcm_lora_sd15/README.md)
edits 50 images with four LCM steps, strength 0.6 and guidance 1.0.
The ImgEdit Judge runs on C500 in BF16 with SDPA and uses the same default
image processor as the A100 evaluator.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_sd15
```

Run [LCM-LoRA for SDXL on C500](../../tianyi/platforms/MUXI_C500/lcm_lora_sdxl/README.md) on the same images and instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model lcm_lora_sdxl
```

[LCM SDXL on C500](../../tianyi/platforms/MUXI_C500/lcm_sdxl/README.md)
uses four LCM steps, strength 0.5 and guidance 1.5 for the 50 edits.
ImgEdit Judge uses the same image processor as A100 in Transformers 4.51.3.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_sdxl
```

[LCM SSD-1B on C500](../../tianyi/platforms/MUXI_C500/lcm_ssd_1b/README.md)
edits the same 50 images as A100 with seeds 42–91, four LCM steps, strength
0.5 and guidance 1.0. ImgEdit Judge scores each edit against the source
image and instruction using BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_ssd_1b
```

[T2I-Adapter Canny on C500](../../tianyi/platforms/MUXI_C500/t2i_adapter_canny_sdxl/README.md)
uses 30 Euler ancestral steps, guidance 7.5, adapter scale 0.8 and device
seeds 42–91. ImgEdit Judge scores the 50 edits with the A100 slow image
processor, BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model t2i_adapter_canny_sdxl
```

[LCM-LoRA for SSD-1B on C500](../../tianyi/platforms/MUXI_C500/lcm_lora_ssd_1b/README.md)
uses the same 50 RGB inputs and device seeds 42–91 as A100. ImgEdit Judge
scores the edits with the slow image processor, BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_ssd_1b
```

[IP-Adapter-Instruct on C500](../../tianyi/platforms/MUXI_C500/ip_adapter_instruct/README.md)
runs 30 DDIM steps at 1024 × 1024 using device seeds 42–91.
ImgEdit Judge scores all 50 edits with the same slow image processor as A100,
BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ip_adapter_instruct
```

Run [GPT-Image-Edit on C500](../../tianyi/platforms/MUXI_C500/gpt_image_edit/README.md) with the same 50 edits and the same judge weights as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model gpt_image_edit
```

Run [IC-Custom on C500](../../tianyi/platforms/MUXI_C500/ic_custom/README.md) with the position-free image-editing route and the same 50 source images as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ic_custom
```

[Instruction-Tuning SD Cartoonizer on C500](../../tianyi/platforms/MUXI_C500/instruct_cartoonizer/README.md)
edits the same 50 images as A100 with seeds 42–91. Both runs use the original
ImgEdit instructions and the BF16 Judge with the Transformers 4.51 image processor.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instruct_cartoonizer
```

Run [InstructIR on C500](../../tianyi/platforms/MUXI_C500/instructir/README.md) at each source image's original resolution.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instructir
```

[Fixer on C500](../../tianyi/platforms/MUXI_C500/fixer/README.md) restores each
of the same 50 source images with a single BF16 step. The ImgEdit Judge runs
on CPU and uses the original source image and edit instruction for scoring.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model fixer
```

Run [MAXIM S-3 SIDD on C500](../../tianyi/platforms/MUXI_C500/maxim_s3_sidd/README.md) on the same 50 source images. The model runs its denoising stage for each source.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model maxim_s3_sidd
```

Run [LBM Relighting on C500](../../tianyi/platforms/MUXI_C500/lbm_relighting/README.md) with one BF16 relighting step per image.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lbm_relighting
```

Run [Qwen-Image-Edit-2509-Fusion on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit_2509_fusion/README.md) on the same images and instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit_2509_fusion
```

Run the [Qwen Edit 2509 Workflow on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2509_workflow/README.md) with its BF16 base and full-frame DiffSynth ControlNet.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_workflow
```

Run [Qwen Image Edit 2509 Relight on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_relight/README.md) with the Relight and 8-step Lightning adapters.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_relight
```

Run [Qwen Edit 2509 Photous on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2509_photous/README.md) with the original RGB inputs.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_2509_photous
```

Run [Qwen Edit 2509 Next Scene on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_next_scene/README.md) on the same 50 editing instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_next_scene
```

Run [Qwen Edit General Remover on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_general_remover/README.md) on the same 50 editing instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_general_remover
```

Run [Qwen Image Edit MeiTu on C500](../../tianyi/platforms/MUXI_C500/joyfox_qwen_meitu/README.md) using its four-step editing workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model joyfox_qwen_meitu
```

Run [Qwen Image Edit on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit/README.md) on the same source images and instructions.

```bash
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit
```

Run [FLUX.2 [dev] on C500](../../tianyi/platforms/MUXI_C500/flux2_dev/README.md) with access to the gated checkpoint.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_dev
```

Run [FLUX.2-dev-NVFP4 on C500](../../tianyi/platforms/MUXI_C500/flux2_dev_nvfp4_edit/README.md) with the original ComfyUI graph and mixed NVFP4 checkpoint.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_dev_nvfp4_edit
```

Run [FLUX.2 Klein 4B on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_4b_edit/README.md) with the four-step image-editing pipeline.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_4b_edit
```

Run [FLUX.2 Klein 4B FP8 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_4b_fp8_edit/README.md) with the scaled FP8 checkpoint.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_4b_fp8_edit
```

Run [FLUX.2 Klein 9B on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_9b_edit/README.md) with access to the gated checkpoint.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_9b_edit
```

Run [FLUX.2 Klein 9B FP8 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_9b_fp8_edit/README.md) with the original four-step editing graph.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_fp8_edit
```

Run [FLUX.2 Klein 9B NVFP4 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_9b_nvfp4_edit/README.md) with the original ComfyUI workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_9b_nvfp4_edit
```

Run [FLUX.2 Klein Base 4B on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_base_4b_edit/README.md) with the 50-step BF16 pipeline.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_4b_edit
```

Run [FLUX.2 Klein Base 4B NVFP4 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_base_4b_nvfp4_edit/README.md) with the 20-step image-editing workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_4b_nvfp4_edit
```

Run [FLUX.2 Klein Base 9B on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_base_9b_edit/README.md) with access to the gated checkpoint.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_9b_edit
```

[Klein 4B Background Remove LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_background_remove_lora/README.md)
passes the full RGB image to Klein. The pipeline chooses the output size.
The trigger phrase is used only for generation. The judge scores all 50
edits against the original instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_background_remove_lora
```

[Klein 4B Outpaint LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_outpaint_lora/README.md)
fits each RGB input within 512 × 512 and uses the resulting dimensions
for generation. The evaluation uses the original ImgEdit images without
adding a green border.
The trigger phrase is used only for generation. The judge scores all 50
edits against the original instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_outpaint_lora
```

Run [FLUX.2 Klein Virtual Tryoff on C500](../../tianyi/platforms/MUXI_C500/klein_virtual_tryoff/README.md) with the same 768 × 1024 sampling settings as A100.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model klein_virtual_tryoff
```

Blueprint Wireframe uses the original RGB reference and edit instruction with four denoising steps. [C500 inference](../../tianyi/platforms/MUXI_C500/klein_blueprint_wireframe/README.md)

~~~sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_blueprint_wireframe
~~~

Run [FLUX.2 Klein Spritesheet LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_spritesheet_lora/README.md) with BF16 reference encoding on the CPU.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model klein_spritesheet_lora
```

Run [FLUX.2 Klein 9B Mannequin on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_9b_mannequin/README.md) with the original one-megapixel ComfyUI graph.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_9b_mannequin
```

Run [Unsloth FLUX.1 Kontext GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_kontext_gguf/README.md) with the Q4_K_M checkpoint and original reference images.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model unsloth_kontext_gguf
```

Run [SDXL Base 1.0 image-to-image on C500](../../tianyi/platforms/MUXI_C500/sdxl_base_1_img2img/README.md) with the original FP16 pipeline and 1024 × 1024 inputs.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sdxl_base_1_img2img
```

Run [Fluffy Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/fluffy_kontext_lora/README.md) with the original one-megapixel workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model fluffy_kontext_lora
```

For [FLUX.1 Kontext Dev](../../tianyi/platforms/MUXI_C500/flux1_kontext_dev/README.md),
prepare the inputs and generate 47 edits on C500. Preparation skips cases
433, 1020 and 1026 and preserves the original seeds.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase generate
```

Share or copy `outputs/flux1_kontext_dev/imgedit47_muxic500/` to the same
path on the A100 host and run the ImgEdit Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase score
```

Run [6chan FLUX.1 Kontext FP8 on C500](../../tianyi/platforms/MUXI_C500/flux1_kontext_dev_fp8/README.md) with the original 50-image scoring cohort.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux1_kontext_dev_fp8
```

Run [InScene Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/inscene_kontext_lora/README.md) with the original scene-editing prompt prefix.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model inscene_kontext_lora
```

For [Kontext Make Person Real](../../tianyi/platforms/MUXI_C500/kontext_make_person_real/README.md),
prepare the 50 inputs and generate the edits on C500. The model uses the
same portrait prompt prefix and 512 × 512 center crop as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_make_person_real --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_make_person_real --phase generate
```

Share or copy `outputs/kontext_make_person_real/imgedit50_muxic500/` to the
same path on the A100 host. Run the ImgEdit Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_make_person_real --phase score
```

Run [Overlay Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/overlay_kontext_lora/README.md) with the same `place it` prefix as A100.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model overlay_kontext_lora
```

Run [Glass Prism Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/glass_prism_kontext_lora/README.md) with the full reference images and original CPU seeds.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model glass_prism_kontext_lora
```

Run [Zoom Out Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/zoom_out_kontext_lora/README.md) with the original benchmark instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model zoom_out_kontext_lora
```

Run [Fuse It Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/fuse_it_kontext_lora/README.md) with the same generation prefix and original Judge instructions as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model fuse_it_kontext_lora
```

Run [Extract Clothes V2 Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/extract_clothes_v2_kontext_lora/README.md) with the original benchmark instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model extract_clothes_v2_kontext_lora
```

Run [HXHY Realistic Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/hxhy_realistic_kontext_lora/README.md) with the original benchmark instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model hxhy_realistic_kontext_lora
```

Run [Isometric Game Assets Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/isometric_game_assets_kontext_lora/README.md) with the original benchmark instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model isometric_game_assets_kontext_lora
```

Run [calcuis Qwen-Image-Edit GGUF on C500](../../tianyi/platforms/MUXI_C500/calcuis_qwen_image_edit_gguf/README.md) with the author's GGUF loaders.

```bash
python3 evaluation/imgedit/evaluate_MUXIC500.py --model calcuis_qwen_image_edit_gguf
```

Run [InstantX Qwen Image ControlNet Inpainting on C500](../../tianyi/platforms/MUXI_C500/instantx_qwen_controlnet_inpaint/README.md) with the same full-frame mask as A100.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model instantx_qwen_controlnet_inpaint
```

Run [Qwen Image Edit 2509 on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit_2509/README.md) on the same source images and instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit_2509
```

Run [QuantStack Qwen-Image-Edit-2509 GGUF on C500](../../tianyi/platforms/MUXI_C500/quantstack_qwen_image_edit_2509_gguf/README.md) with the Q6_K checkpoint.

```bash
python3 evaluation/imgedit/evaluate_MUXIC500.py --model quantstack_qwen_image_edit_2509_gguf
```

Run [Qwen Image Edit 2511 on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit_2511/README.md) on the same source images and instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit_2511
```

Run [unsloth Qwen-Image-Edit-2511 GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_qwen_image_edit_2511_gguf/README.md) with the Q4_K_M checkpoint.

```bash
python3 evaluation/imgedit/evaluate_MUXIC500.py --model unsloth_qwen_image_edit_2511_gguf
```

Run [Ultra-Realistic Portrait on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_ultra_realistic_portrait/README.md) with the Qwen Image Edit 2511 base and the portrait adapter.

```bash
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_2511_ultra_realistic_portrait
```

**Paired scoring on A100**

For [Qwen Image Edit 2511 FP8](../../tianyi/platforms/MUXI_C500/qwen_image_edit_2511_fp8/README.md),
prepare the 50 inputs and generate the edits on C500. Both sets of edits
used the same A100 Judge for the published comparison.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_fp8 --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_fp8 --phase generate
```

Share or copy `outputs/qwen_image_edit_2511_fp8/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_fp8 --phase score --a100-judge
```

For other models with a paired run, replace the model name in all three
commands and share its output directory. The model README lists the
commands for that run.

Run [Qwen-Image-Edit-2511 SDNQ on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit_2511_sdnq/README.md) with the UINT4 rank-128 checkpoint.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_sdnq
```

Run [Qwen Edit 2509 Flat Log Color on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_flat_log_color/README.md) with the model's fixed log-color prompt prefix.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_flat_log_color
```

Run [Qwen Edit 2509 Book Flatten and Crop on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_book_flatten/README.md) with the original book-editing prompt prefix.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_book_flatten
```

[Qwen Image Edit 2509 InScene on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_inscene_2509/README.md)
uses 50 steps and true CFG 4 with a CPU generator. ImgEdit Judge scored
the 50 edits with the slow image processor. The normalized mean was
**0.784** on C500 and **0.752** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_inscene_2509
```

Run [Qwen Image Edit InSubject on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_insubject/README.md) with the original centered crop and instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_insubject
```

Run [ThisPerson on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_thisperson/README.md) on the same 50 RGB images and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_thisperson
```

Run [FireRed Image Edit 1.0 on C500](../../tianyi/platforms/MUXI_C500/firered_image_edit_1/README.md) with the original RGB inputs and 20 denoising steps. Its evaluation runs the BF16 Judge with CPU SDPA.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model firered_image_edit_1
```

Run [Waifu-Inpaint-XL on C500](../../tianyi/platforms/MUXI_C500/waifu_inpaint_xl/README.md) with the same full-frame white mask and CUDA seeds as the A100 workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model waifu_inpaint_xl
```

Run [FLUX.2 Klein Base 9B NVFP4 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_base_9b_nvfp4_edit/README.md) with the author's small VAE decoder and one-megapixel workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_9b_nvfp4_edit
```

Run [FLUX.2 Klein RefControl Canny on C500](../../tianyi/platforms/MUXI_C500/klein_refcontrol_canny/README.md) with its edge map and reference image in the original order.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model klein_refcontrol_canny
```

Run [JoyAI Image Edit Plus on C500](../../tianyi/platforms/MUXI_C500/joyai_image_edit_plus_comfyui/README.md) with the author's single-reference ComfyUI workflow.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model joyai_image_edit_plus_comfyui
```

Run [Diffree on C500](../../tianyi/platforms/MUXI_C500/diffree/README.md) with the original input dimensions derived by its resize policy and the final mask-blended image.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model diffree
```

Run [Qwen2VL-Flux on C500](../../tianyi/platforms/MUXI_C500/qwen2vl_flux/README.md) in the author's variation mode with 28 steps and guidance 3.5.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen2vl_flux
```

Run [Texture2Albedo v2 on C500](../../tianyi/platforms/MUXI_C500/texture2albedo_v2/README.md) with the frozen ImgEdit instructions and the author's output resize.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model texture2albedo_v2
```

Run [FIBO Edit RMBG on C500](../../tianyi/platforms/MUXI_C500/fibo_edit_rmbg/README.md) to score its RGBA foregrounds against the original ImgEdit instructions.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model fibo_edit_rmbg
```

Run [UMO for OmniGen2 on C500](../../tianyi/platforms/MUXI_C500/umo_omnigen2/README.md) with the same source photos, instructions, and seeds as A100.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model umo_omnigen2
```

[OmniGen v1 on C500](../../tianyi/platforms/MUXI_C500/omnigen_v1/README.md)
appends an image reference to each of the 50 instructions for inference.
ImgEdit Judge receives the original instructions and scores the edits with
the slow Qwen2-VL image processor, BF16 and FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model omnigen_v1
```

Run [YOSO StableDelight on C500](../../tianyi/platforms/MUXI_C500/yoso_delight/README.md) using the original lighting removal predictor at processing resolution 2048.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model yoso_delight
```

Run [FLUX.1-dev Edit v0 on C500](../../tianyi/platforms/MUXI_C500/flux_dev_edit_v0/README.md) with the source image dimensions and the original conditioning prompt.

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux_dev_edit_v0
```

For masked reconstruction with [LaMa on C500](../../tianyi/platforms/MUXI_C500/lama_onnx/README.md), use the frozen crops and masks for the same 50 samples.

```sh
python3 -m evaluation.lama_imgedit.evaluate_MUXIC500 --model lama_onnx
```

Run [QuantStack FLUX.1 Kontext Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/quantstack_kontext_gguf/README.md) with the same 50 reference images, instructions and Judge rubric.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantstack_kontext_gguf
```

Run [vantagewithai Qwen-Image-Edit-2511 GGUF on C500](../../tianyi/platforms/MUXI_C500/vantage_qwen_image_edit_2511_gguf/README.md) with Q4_K_M weights on the same 50 reference images and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model vantage_qwen_image_edit_2511_gguf
```

Run [Unsloth FLUX.2 Klein Base 4B GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_flux2_klein_base_4b_gguf/README.md) on the same 50 edits, with the Klein workflow and its original image conditioning.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_flux2_klein_base_4b_gguf
```

### PanelPainter V3 on C500

PanelPainter V3 uses the frozen 50-image ImgEdit subset. The evaluator
applies the original editing instructions and CPU seeds, then runs the
ImgEdit Judge on C500.
[PanelPainter inference](../../tianyi/platforms/MUXI_C500/panelpainter/README.md)

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model panelpainter
```

### DRA-Ctrl on C500

DRA-Ctrl uses the same 50 source descriptions, edit instructions and
seeds as A100. The evaluator downloads the ImgEdit subset, runs the
style-transfer route and scores the resulting images with the ImgEdit Judge.
[DRA-Ctrl inference](../../tianyi/platforms/MUXI_C500/dra_ctrl/README.md)

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dra_ctrl
```

[Kontext Big Head LoRA on C500](../../tianyi/platforms/MUXI_C500/kontext_big_head_lora/README.md)
uses the same 50 images, instructions and seeds as A100. The shared
ImgEdit Judge scored both sets of outputs at 2.75 out of 5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_big_head_lora
```

[Extract Clothes Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/extract_clothes_kontext_lora/README.md)
uses the fixed 50 ImgEdit samples and the same prompt prefix as A100.
The C500 judge mean was 2.14 out of 5.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model extract_clothes_kontext_lora
```

[QuantStack FLUX.2 Klein 9B KV GGUF on C500](../../tianyi/platforms/MUXI_C500/quantstack_klein_9b_kv_gguf/README.md)
runs the same 50 ImgEdit instructions. The scorer uses the pinned BF16
ImgEdit Judge with FlashAttention 2.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantstack_klein_9b_kv_gguf
```

[Klein 4B Object Remove LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_object_remove_lora/README.md)
uses the original 50 images without adding highlights or making thumbnails.
The BF16 base model runs 28 steps with guidance 5 and LoRA weight 1.1.
The judge uses the same image processor as A100 (Transformers 4.51.3)
and scores each edit against the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_object_remove_lora
```

[Klein 4B Zoom LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_zoom_lora/README.md)
uses the 50 original ImgEdit inputs without adding highlights. Generation uses a Lanczos thumbnail within 512 × 512 and the prefix `Zoom into the red highlighted area`. The judge receives the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_zoom_lora
```

[Qwen Image Edit Face-to-Portrait on C500](../../tianyi/platforms/MUXI_C500/qwen_face_to_portrait/README.md)
uses 50 ImgEdit samples and CPU seeds 42–91. The runner resizes the source to 512 × 512, crops (125, 65, 385, 335) and resizes that crop to 512 × 512. It uses the same rectangle for every input.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_face_to_portrait
```

[Qwen Image Edit InScene on C500](../../tianyi/platforms/MUXI_C500/peteromallet_qwen_edit_inscene/README.md)
uses 50 ImgEdit samples and CPU seeds 42–91. The runner resizes the RGB source to 512 × 512 and passes the original instruction to the model.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model peteromallet_qwen_edit_inscene
```

[Qwen Image Edit Anything to Real Characters on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_real_characters/README.md)
uses 50 ImgEdit samples and CPU seeds 42–91. The runner resizes the image to 512 × 512 and adds the prefix `transform the image to realistic photograph` for generation only.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_real_characters
```

[Qwen Image Edit Multiple Characters on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_multiple_characters/README.md)
uses 50 ImgEdit samples and CPU seeds 42–91. The runner fits the source within 768 × 768 using Lanczos and keeps its aspect ratio. It passes the original instruction to the model.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_multiple_characters
```

[Qwen Green-Screen Inpainting on C500](../../tianyi/platforms/MUXI_C500/qwen_green_screen_inpainting/README.md)
masks the full frame in green for all 50 samples. The judge sees each original source image, the instruction and the generated result. This protocol leaves no unmasked region for measuring local context preservation.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_green_screen_inpainting
```

[Qwen Image Edit Multiple Angles on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_multiple_angles/README.md)
uses 50 ImgEdit samples and CPU seeds 42–91. The runner passes the original RGB image and instruction to the model without resizing the input.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_multiple_angles
```

[Edit-R1 Qwen Image Edit 2509 on C500](../../tianyi/platforms/MUXI_C500/edit_r1_qwen_2509/README.md)
uses each of the 50 RGB sources at its original size. Generation uses 40 steps and CPU seeds 42–91. The judge scores the resulting images against the original instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model edit_r1_qwen_2509
```

[JoyAI Image Edit on C500](../../tianyi/platforms/MUXI_C500/joyai_image_edit/README.md)
uses the original RGB images and instructions for all 50 edits. Generation uses device seeds 42–91, 40 steps and guidance 4. The pipeline selects each output size.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyai_image_edit
```

[FLUX.2 Klein KV 9B on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_kv_9b_edit/README.md)
requires two render nodes for generation. Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` before running the 50 edits. The judge uses the first card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_kv_9b_edit
```

[FLUX.2 dev NF4 on C500](../../tianyi/platforms/MUXI_C500/flux2_dev_bnb_4bit_edit/README.md)
uses the same prequantized checkpoint, 50 steps, guidance 4 and CPU seeds 42–91 as the A100 run. ImgEdit scores all 50 generated images against their original sources and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev_bnb_4bit_edit
```

[Anything2Real on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_anything2real/README.md)
uses 512 × 512 RGB inputs, 12 steps and true CFG 4 for the 50 edits. The judge uses FlashAttention with PyTorch rotary embeddings.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_anything2real
```

[Qwen Edit 2511 Extract Outfit on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_extract_outfit/README.md)
uses the original 50 RGB images, 40 steps and true CFG 4. The Judge uses the
original instructions and the slow image processor on both platforms.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_extract_outfit
```

[Virtual Try-On Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/virtual_tryon_kontext_lora/README.md)
uses the full RGB image, 28 steps and guidance 2.5. The Judge scores all
50 general ImgEdit examples using the instructions without the try-on prefix.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model virtual_tryon_kontext_lora
```

[Qwen Edit Skin on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_skin/README.md)
uses the same 512 × 512 RGB inputs, 12 steps and true CFG 4 as A100. The Judge reads each of the 50 original instructions without the skin-detail trigger.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_skin
```

[Qwen Edit Anything2Real Alpha on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_anything_to_real/README.md)
uses the Alpha adapter at weight 0.8 and 30 steps with true CFG 4. ImgEdit Judge scores all 50 outputs against the original images and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_anything_to_real
```

[Qwen Edit 2509 Texture Application on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_apply_texture/README.md)
uses the [A100 task instructions](../../tianyi/models/qwen_edit_apply_texture/imgedit_instructions.json)
for both generation and scoring. The 50 application prompts specify a crochet texture and a target object.
The resulting score applies to this texture task only.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_apply_texture
```

[Qwen Edit 2509 Texture Extraction on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_extract_texture/README.md)
uses the [A100 task instructions](../../tianyi/models/qwen_edit_extract_texture/imgedit_instructions.json)
for both generation and scoring. Each of the 50 extraction prompts identifies a source object and describes its texture.
The resulting score applies to this texture task only.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_extract_texture
```

[Qwen Edit 2511 Object Adder on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_object_adder/README.md)
uses the original 50 RGB inputs, 20 steps and true CFG 1. The normalized
ImgEdit Judge mean was 0.634 on C500 and 0.618 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_object_adder
```

[Qwen Image Edit LoRA Collection on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_lora_collection/README.md)
scores the Anime adapter on 50 images. Both platforms use 50 steps and
true CFG 4. The normalized mean was 0.734 on C500 and 0.748 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_lora_collection
```

[Depth Reference Fusion Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/depth_reference_fusion_kontext_lora/README.md)
uses the 50 original ImgEdit inputs and instructions with seeds 42 through 91.
The normalized Judge mean was 0.694 on C500 and 0.724 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model depth_reference_fusion_kontext_lora
```

[Krea 2 ReID on C500](../../tianyi/platforms/MUXI_C500/krea2_reid/README.md)
uses eight steps at 512 × 512 with the ReID adapter at weight 1.
The normalized mean over 50 edits was 0.600 on C500 and 0.578 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_reid
```

[Krea 2 Depth ControlNet on C500](../../tianyi/platforms/MUXI_C500/krea2_depth_controlnet/README.md)
estimates depth from each of the 50 source images and runs eight Turbo
steps with CFG 0 and mu 1.15. The BF16 ImgEdit Judge scored the edits
at **2.85/5 (0.570)** on C500 and **2.75/5 (0.550)** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_depth_controlnet
```

[Step1X-Edit v1.2 on C500](../../tianyi/platforms/MUXI_C500/step1x_edit_v1p2/README.md)
runs the final pipeline at 50 steps and true CFG 6 with thinking and
reflection enabled. The normalized mean over 50 edits was 0.776 on C500
and 0.758 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model step1x_edit_v1p2
```

[Step1X-Edit v1.2 Preview on C500](../../tianyi/platforms/MUXI_C500/step1x_edit_v1p2_preview/README.md)
runs the preview pipeline at 28 steps and true CFG 4 with thinking and
reflection enabled. The normalized mean over 50 edits was 0.750 on C500
and 0.746 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model step1x_edit_v1p2_preview
```

[NextStep-1-Large-Edit on C500](../../tianyi/platforms/MUXI_C500/nextstep_1_large_edit/README.md)
uses 50 sampling steps with text guidance 7.5 and image guidance 2.
The normalized mean over 50 edits was 0.658 on C500 and 0.678 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nextstep_1_large_edit
```

[Step1X-Edit i1258 on C500](../../tianyi/platforms/MUXI_C500/step1x_edit_i1258/README.md)
uses the v1.0 checkpoint at size level 1024 with 28 steps and CFG 6.
The normalized mean over 50 edits was 0.672 on C500 and 0.690 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model step1x_edit_i1258
```

[OmniConsistency on C500](../../tianyi/platforms/MUXI_C500/omniconsistency/README.md)
keeps the oil painting LoRA active for all 50 instructions. Both platforms
use 20 steps and guidance 3.5. The normalized mean was 0.470 on C500 and
0.468 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model omniconsistency
```

[DreamOmni2 on C500](../../tianyi/platforms/MUXI_C500/dreamomni2/README.md)
rewrites each instruction before sampling with 30 steps and guidance 3.5.
ImgEdit Judge scores the original instruction and image pair. The normalized
mean over 50 edits was 0.698 on C500 and 0.726 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamomni2
```

[DreamOmni2 7.6B GGUF on C500](../../tianyi/platforms/MUXI_C500/dreamomni2_gguf/README.md)
rewrites instructions on CPU and edits on one C500 with 30 steps and
guidance 3.5. ImgEdit Judge scores the original instructions on C500.
The normalized mean across 50 edits was 0.702 on C500 and 0.680 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamomni2_gguf
```

[Nunchaku FLUX.1 Fill on C500](../../tianyi/platforms/MUXI_C500/nunchaku_flux_fill/README.md)
uses a full-white mask with 50 steps and guidance 30. The normalized
ImgEdit Judge mean over 50 instructions was 0.476 on C500 and 0.470 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_flux_fill
```

[Nunchaku FLUX.1 Kontext on C500](../../tianyi/platforms/MUXI_C500/nunchaku_flux_kontext/README.md)
uses 28 steps and guidance 2.5. The normalized ImgEdit Judge mean
over 50 instructions was 0.688 on C500 and 0.714 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_flux_kontext
```

[MIT HAN Lab SVDQuant FLUX.1 Fill on C500](../../tianyi/platforms/MUXI_C500/mit_svdq_int4_flux_fill/README.md)
uses MIT HAN Lab’s two-file checkpoint with 20 steps and guidance 30.
The normalized ImgEdit Judge mean over 50 edits was 0.442 on C500 and 0.454 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model mit_svdq_int4_flux_fill
```

[Realism Detailer Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/realism_detailer_kontext_lora/README.md)
applies the portrait crop before each edit and scores the result against the original photo.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model realism_detailer_kontext_lora
```

[Light Fix Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/light_fix_kontext_lora/README.md)
fits each source to 512×512 and runs 20 steps per edit.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model light_fix_kontext_lora
```

[Sketch to Image Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/sketch_to_image_kontext_lora/README.md)
uses 28 steps for each 512×512 edit.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sketch_to_image_kontext_lora
```

[Turnaround Sheet Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/turnaround_sheet_kontext_lora/README.md)
keeps the original input framing and generates 1024×512 outputs.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model turnaround_sheet_kontext_lora
```

[iOS Emoji Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/ios_emoji_kontext_lora/README.md)
adds the emoji style prefix before inference and scores the original editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ios_emoji_kontext_lora
```

[General Remover Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/general_remover_kontext_lora/README.md)
uses automatic sizing and guidance 2.5 for all 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model general_remover_kontext_lora
```

[Qwen Edit 2511 Object Remover v2 on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_object_remover_v2/README.md)
passes the original RGB inputs to the adapter without adding a mask.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_object_remover_v2
```

[Qwen Edit 2511 Studio DeLight on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_studio_delight/README.md)
resizes each source to 512×512 and uses the neutral lighting prefix.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_studio_delight
```

[Qwen Edit 2511 Zoom Master on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_zoom_master/README.md)
resizes the 50 RGB inputs to 512×512 without drawing extra annotations.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_zoom_master
```

[Qwen Edit 2511 Anime on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_anime/README.md)
uses the slow image processor from Transformers 4.51.3 for ImgEdit Judge.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_anime
```

[Qwen Edit 2511 Hyper-Realistic Portrait on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_hyper_realistic_portrait/README.md)
uses 512×512 inputs and a portrait prefix for all 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_hyper_realistic_portrait
```

[Qwen Edit 2511 Object Remover on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_object_remover/README.md)
keeps the original framing and uses 24 steps for each edit.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_object_remover
```

[Joyfox Upscale2K on C500](../../tianyi/platforms/MUXI_C500/joyfox_qwen_edit_2511_upscale_2k/README.md)
edits the original RGB images at their source aspect ratios. Generate all 50
edits on C500. Share `outputs/joyfox_qwen_edit_2511_upscale_2k/imgedit50_muxic500`
with the A100 host or copy it there before scoring.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_edit_2511_upscale_2k --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_edit_2511_upscale_2k --phase generate

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_edit_2511_upscale_2k --phase score
```

The A100 Judge scored both sets with FlashAttention 2. The mean was 2.38/5
(0.476) on C500 and 2.31/5 (0.462) on A100. The earlier A100 score of 0.370
paired 49 outputs with the wrong inputs. The corrected run reused nine
verified outputs and regenerated 41. Both scores include all 50 responses.

[Qwen Edit 2511 Unblur Upscale on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_unblur_upscale/README.md)
blurs the input before inference and scores the restoration against the original photo.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_unblur_upscale
```

[YouTube Thumbnails Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/youtube_thumbnails_kontext_lora/README.md)
uses a 1536×1024 input crop and scores the 768×512 output against the original photo.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model youtube_thumbnails_kontext_lora
```

[Photo Restore Kontext on C500](../../tianyi/platforms/MUXI_C500/photo_restore_kontext/README.md)
uses the 50 restoration instructions and unmodified source photos for both generation and scoring.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model photo_restore_kontext
```

[Relighting Kontext LoRA v3 on C500](../../tianyi/platforms/MUXI_C500/relighting_kontext_lora_v3/README.md)
uses a 512×512 center crop for inference and the original image for scoring.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model relighting_kontext_lora_v3
```

[Ghibli Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/ghibli_kontext_lora/README.md)
uses 1024×1024 inputs and CPU seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ghibli_kontext_lora
```

[Wojak Kontext LoRA on C500](../../tianyi/platforms/MUXI_C500/wojak_kontext_lora/README.md)
uses a 512×512 center crop and 20 steps. The style prefix applies only to generation.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model wojak_kontext_lora
```

[Qwen Edit 2511 3D Style on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_3d_style/README.md)
keeps the original RGB inputs and uses CPU seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_3d_style
```

[Qwen Edit 3D Chibi on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_chibi_style/README.md)
uses the A100-compatible random number generator on C500 and scores the 1024×1024 outputs.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_chibi_style
```

[SDXL 1.0 Refiner on C500](../../tianyi/platforms/MUXI_C500/sdxl_refiner_1_img2img/README.md)
uses the original image sizes, with aesthetic scores 6 and 2.5 for the positive and negative conditions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_refiner_1_img2img
```

[Stable Diffusion 3 Medium Image-to-Image on C500](../../tianyi/platforms/MUXI_C500/sd3_medium_img2img/README.md)
resizes each input to 1024×1024 and uses the A100-compatible random number generator on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd3_medium_img2img
```

[LongCat-Image-Edit on C500](../../tianyi/platforms/MUXI_C500/longcat_image_edit/README.md)
passes the full RGB image to the pipeline and runs 50 steps with guidance 4.5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model longcat_image_edit
```

[LongCat-Image-Edit-Turbo on C500](../../tianyi/platforms/MUXI_C500/longcat_image_edit_turbo/README.md)
passes the full RGB image to the pipeline and runs 8 steps with guidance 1.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model longcat_image_edit_turbo
```

[FLUX.2 Klein Real Characters on C500](../../tianyi/platforms/MUXI_C500/klein_real_characters/README.md)
uses one source image per edit and a CPU generator with seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_real_characters
```

[Qwen Image Edit Causal on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit_causal/README.md)
passes each RGB source as a single-image list and samples four steps with true CFG 1.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_causal
```

[Runware Qwen Image Edit on C500](../../tianyi/platforms/MUXI_C500/runware_qwen_image_edit/README.md)
uses the A100-compatible random number generator on C500 with seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model runware_qwen_image_edit
```

[Qwen Edit 2509 Upscale LoRA on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2509_upscale_lora/README.md)
uses the same two enhancement LoRAs and Lightning adapter for all 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_upscale_lora
```

[FLUX.2 Klein 9B True V2 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_9b_true_v2/README.md)
requires two cards for inference. Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the allocated render nodes. The judge uses only the first card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_true_v2
```

[FLUX.2 Klein 9B True V1 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_9b_true_v1/README.md)
uses the True V1 checkpoint and the same 25-step Euler sampler for all 50 images.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_true_v1
```

[FLUX.2 Klein Base 9B Enhanced Details on C500](../../tianyi/platforms/MUXI_C500/klein_base_9b_enhanced_details_lora/README.md)
uses all 50 original RGB images and instructions. The Judge mean includes all responses, including the nine C500 and ten A100 responses that violated the rubric’s score ordering.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_base_9b_enhanced_details_lora
```

[FLUX.2 Klein Base 9B Distill LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_base_9b_distill_lora/README.md)
uses one source image per instruction and the same LoRA strength of 0.3 for all 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_base_9b_distill_lora
```

[Kandinsky 2.1 Image-to-Image on C500](../../tianyi/platforms/MUXI_C500/kandinsky_2_1_img2img/README.md)
uses the same prior and decoder settings for all 50 images. Set `MUXI_RENDER_DEVICE` to one allocated render node for inference and scoring.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kandinsky_2_1_img2img
```

[FLUX.2 Multi-Angles LoRA v2 on C500](../../tianyi/platforms/MUXI_C500/flux2_multi_angles_v2/README.md)
resizes each source to 512 × 512. The judge uses the original image and instruction to assess each of the 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_multi_angles_v2
```

[InstructPix2Pix on C500](../../tianyi/platforms/MUXI_C500/instruct_pix2pix/README.md)
keeps the original image sizes, including the 3840 × 2160 input. Set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instruct_pix2pix
```

[Qwen Image Edit 2511 Lightning (4 steps) on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_2511_lightning_4step/README.md)
runs the four-step BF16 adapter on 50 single-image edits. Set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_lightning_4step
```

[JoyAI-Image-Edit (native) on C500](../../tianyi/platforms/MUXI_C500/joyai_image_edit_native/README.md)
uses 50 edits with the native BF16 checkpoint, a base size of 1024, 50 steps
and guidance 4.0. The three Judge scores per image gave **0.806** on C500
and **0.842** on A100. Both means include responses flagged for score order
(15 on C500 and 13 on A100).

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyai_image_edit_native
```

[OneReward FP8 on C500](../../tianyi/platforms/MUXI_C500/onereward_fp8/README.md)
edits each of the 50 source images with a full white mask, 50 steps and
true CFG 4. Both platforms scored 2.45/5 (0.49). The means include responses
flagged for score order (18 on C500 and 14 on A100).

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model onereward_fp8
```

[OneReward on C500](../../tianyi/platforms/MUXI_C500/onereward/README.md)
uses a full white mask for each of the 50 source images. Set
`MUXI_RENDER_DEVICE` to the allocated render node and export `HF_TOKEN`
with access to FLUX.1 Fill dev. Generation uses seeds 42–91.
ImgEdit Judge reports the mean divided by five.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model onereward
```

[FLUX.2 Klein Base 9B FP8 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_base_9b_fp8_edit/README.md)
uses the original RGB images, 50 steps, guidance 4 and device seeds 42–91.
The 50 edits scored **0.780** on C500 and **0.766** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_9b_fp8_edit
```

[FLUX.2 Klein Base 4B FP8 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_base_4b_fp8_edit/README.md)
uses the original RGB images, 50 steps, guidance 4 and device seeds 42–91.
The 50 edits scored **0.706** on C500 and **0.718** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_4b_fp8_edit
```

[Unsloth FLUX.2 Klein 9B GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_flux2_klein_9b_gguf/README.md)
uses the original RGB images, 4 Euler steps, CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.790** on C500 and **0.806** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_flux2_klein_9b_gguf
```

[Unsloth FLUX.2 Klein Base 9B GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_flux2_klein_base_9b_gguf/README.md)
uses the original RGB images, 50 Euler steps, CFG 4 and CPU seeds 42–91.
The 50 edits scored **0.806** on C500 and **0.798** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_flux2_klein_base_9b_gguf
```

[Unsloth FLUX.2 Klein 4B GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_flux2_klein_4b_gguf/README.md)
uses the original RGB images, 4 Euler steps, CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.766** on C500 and **0.758** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_flux2_klein_4b_gguf
```

[FLUX.2 Klein 9B KV FP8 on C500](../../tianyi/platforms/MUXI_C500/flux2_klein_kv_9b_fp8_edit/README.md)
uses the original RGB images, 4 Euler steps, CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.718** on C500 and **0.748** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_kv_9b_fp8_edit
```

[Bullerwins FLUX.1 Kontext Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/bullerwins_kontext_gguf/README.md)
uses the original RGB images, 28 Euler steps, CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.706** on C500 and **0.678** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model bullerwins_kontext_gguf
```

[Unsloth Qwen-Image-Edit-2509 GGUF on C500](../../tianyi/platforms/MUXI_C500/unsloth_qwen_image_edit_2509_gguf/README.md)
uses the original RGB images, 40 Euler steps, CFG 4 and CPU seeds 42–91.
The 50 edits scored **0.762** on C500 and **0.780** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_qwen_image_edit_2509_gguf
```

[FLUX.2 Klein 9B Consistency V2 LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_9b_consistency_lora/README.md)
uses the original RGB images, 4 steps, guidance 1 and device seeds 42–91.
The 50 edits scored **0.758** on C500 and **0.772** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_9b_consistency_lora
```

[FLUX.2 Klein 9B Migration LoRA on C500](../../tianyi/platforms/MUXI_C500/klein_9b_migration_lora/README.md)
uses the original RGB images, 4 steps, guidance 1 and device seeds 42–91.
The 50 edits scored **0.760** on C500 and **0.754** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_9b_migration_lora
```

[Kontext HiRes on C500](../../tianyi/platforms/MUXI_C500/kontext_hires/README.md)
uses 512 × 512 center crops, 20 steps, guidance 3.5 and device seeds 42–91.
The 50 edits scored **0.574** on C500 and **0.592** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_hires
```

[FLUX.2 Klein RefControl Depth on C500](../../tianyi/platforms/MUXI_C500/klein_refcontrol_depth/README.md)
uses the original RGB images, 30 steps, guidance 4 and CPU seeds 42–91.
The 50 edits scored **0.750** on C500 and **0.758** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_refcontrol_depth
```

[FireRed Image Edit 1.1 GGUF on C500](../../tianyi/platforms/MUXI_C500/firered_image_edit_1_1_gguf/README.md)
uses the original RGB images, 40 Euler steps, CFG 4 and CPU seeds 42–91.
The 50 edits scored **0.768** on C500 and **0.790** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model firered_image_edit_1_1_gguf
```

[Qwen Multiple Angles on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_multiple_angles/README.md)
uses the original RGB images, 8 steps, true CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.724** on C500 and **0.702** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_multiple_angles
```

[Qwen White to Scene on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_white_to_scene/README.md)
uses the original RGB images, 8 steps, true CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.734** on C500 and **0.726** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_white_to_scene
```

[Qwen Light Restoration V2 on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_light_restoration/README.md)
uses the original RGB images, 20 steps, true CFG 4 and CPU seeds 42–91.
The 50 edits scored **0.680** on C500 and **0.682** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_light_restoration
```

[Qwen Photo to Anime on C500](../../tianyi/platforms/MUXI_C500/qwen_edit_photo_to_anime/README.md)
uses the original RGB images, 20 steps, true CFG 4 and CPU seeds 42–91.
The 50 edits scored **0.698** on C500 and **0.698** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_photo_to_anime
```

[Qwen White Film to Material on C500](../../tianyi/platforms/MUXI_C500/qwen_white_film_to_material/README.md)
uses the original RGB images, 8 steps, true CFG 1 and CPU seeds 42–91.
The 50 edits scored **0.766** on C500 and **0.754** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_white_film_to_material
```

[QuantStack Qwen-Image-Edit GGUF on C500](../../tianyi/platforms/MUXI_C500/quantstack_qwen_image_edit_gguf/README.md)
uses the original RGB images, 20 Euler steps, CFG 4 and CPU seeds 42–91.
The 50 edits scored **0.746** on C500 and **0.764** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantstack_qwen_image_edit_gguf
```

[LumiPic HDR on C500](../../tianyi/platforms/MUXI_C500/lumipic_hdr/README.md)
uses the same HDR instruction for all 50 source photos. Place the shared
lookup table in `outputs/a100-trig.npz` before inference. ImgEdit Judge
scores the tonemapped PNG previews under the adjustment rubric.
The mean was **1.55/5 (0.310)** on C500 and **1.62/5 (0.324)** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lumipic_hdr
```

[RefControl Pose on C500](../../tianyi/platforms/MUXI_C500/refcontrol_pose_kontext_lora/README.md)
uses the same pose drawing for all 50 ImgEdit photos. Place the shared
lookup table in `outputs/a100-trig.npz`. Judge scores averaged **3.39/5
(0.678)** on C500 and **3.43/5 (0.686)** on A100. The means include the
12 C500 and 14 A100 responses flagged for score ordering.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model refcontrol_pose_kontext_lora
```

[Ovedrive Qwen Image Edit 2509 NF4 on C500](../../tianyi/platforms/MUXI_C500/ovedrive_qwen_edit_2509_nf4/README.md)
uses the original 50 RGB images, seeds 42–91, 20 steps and true CFG 4.
The ImgEdit Judge scored 0.782 on C500 and 0.808 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ovedrive_qwen_edit_2509_nf4
```

[Ovedrive Qwen Image Edit 2511 NF4 on C500](../../tianyi/platforms/MUXI_C500/ovedrive_qwen_edit_2511_nf4/README.md)
uses the original 50 RGB images, seeds 42–91, 20 steps and true CFG 4.
The ImgEdit Judge scored 0.788 on C500 and 0.790 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ovedrive_qwen_edit_2511_nf4
```

[Ovedrive Qwen Image Edit NF4 on C500](../../tianyi/platforms/MUXI_C500/ovedrive_qwen_edit_nf4/README.md)
uses the original 50 RGB images, seeds 42–91, 20 steps and true CFG 4.
The ImgEdit Judge scored 0.792 on C500 and 0.774 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ovedrive_qwen_edit_nf4
```

[FireRed Image Edit 1.1 on C500](../../tianyi/platforms/MUXI_C500/firered_image_edit_1_1/README.md)
uses 40 steps, true CFG 4 and CPU seeds 42–91. The BF16 ImgEdit Judge uses
FlashAttention 2 to score the 50 edits. C500 scored 0.814 and A100 scored 0.818.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model firered_image_edit_1_1
```

[Glittering Portrait on C500](../../tianyi/platforms/MUXI_C500/glittering_portrait_kontext_lora/README.md)
uses the shared [A100 lookup table](../../tianyi/platforms/MUXI_C500/pyramid_flow_sd3/README.md#inference)
for the initial noise. Place `a100-trig.npz` in `outputs/` before generation.
The judge scored all 50 edits, with a normalized mean of **0.614** on C500
and **0.604** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glittering_portrait_kontext_lora
```

[Kontext Chinese Ink on C500](../../tianyi/platforms/MUXI_C500/kontext_chinese_ink/README.md)
uses the Chinese Ink adapter at weight 1 for 50 edits. The FlashAttention 2
judge scored all 50 responses, including those with dimension ordering
warnings. The normalized mean was **0.738** on C500 and **0.724** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_chinese_ink
```

[ICEdit MoE on C500](../../tianyi/platforms/MUXI_C500/icedit_moe_lora/README.md)
scores the edited right half with the original image and instruction.
The FlashAttention 2 judge projects vision patches in FP32 and rounds to
BF16. The normalized mean over 50 edits was **0.654** on C500 and **0.630** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_moe_lora
```

[ChronoEdit 14B on C500](../../tianyi/platforms/MUXI_C500/chronoedit_14b/README.md)
uses the base model with 768 × 512 inputs and temporal reasoning disabled.
The judge scores the fifth frame of each sequence. The normalized mean over
50 edits was **0.666** on C500 and **0.676** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model chronoedit_14b
```

[ChronoEdit 14B Upscaler on C500](../../tianyi/platforms/MUXI_C500/chronoedit_14b_upscaler/README.md)
uses the upscaling LoRA at strength 1. Each source is resized to 384 × 256.
The Judge compares the fifth frame at 768 × 512 with the original source.
Across all 50 edits the normalized mean was **0.662** on C500 and **0.654**
on A100. Both scores include responses with rating-order violations.

~~~sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model chronoedit_14b_upscaler
~~~

[HiDream O1 Image on C500](../../tianyi/platforms/MUXI_C500/hidream_o1_image/README.md)
uses the full BF16 model with 50 FlowUniPC steps. The runner resizes each
native 2048 × 2048 edit to 512 × 512 with Lanczos before scoring. The mean
over 50 edits was **0.770** on C500 and **0.778** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model hidream_o1_image
```

[Qwen Lighting Remap on C500](../../tianyi/platforms/MUXI_C500/qwen_lighting_remap/README.md)
adds a color block to each of the 50 model inputs. The judge uses the original
unmarked images and instructions. The normalized mean was **0.692** on C500
and **0.662** on A100. Both scores include all 50 responses.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_lighting_remap
```

[Qwen-Image-Edit-Pruning on C500](../../tianyi/platforms/MUXI_C500/qwen_image_edit_pruning/README.md)
uses four steps, true CFG 1 and CPU seeds 42–91. The BF16 ImgEdit Judge
uses PyTorch rotary embeddings with FlashAttention 2. The mean score over
50 edits was 3.57/5 on C500 and 3.55/5 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_pruning
```

### Klein 4B ERP Outpaint on C500

[FLUX.2 Klein 4B ERP Outpaint](../../tianyi/platforms/MUXI_C500/klein_360_erp_outpaint/README.md)
uses the projected panorama for generation. The Judge sees the original
photo, the edit instruction and the generated panorama.

Run the complete Diffusers evaluation on C500 with the following command.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_360_erp_outpaint
```

For the published comparison, both sets of 50 images were scored with
the A100 Judge. The normalized means were **0.486** for C500 and **0.464**
for A100. These scores apply to the Diffusers pipeline.

To reproduce that comparison, prepare the inputs and generate on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_360_erp_outpaint \
  --phase prepare --output-dir outputs/erp-c500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_360_erp_outpaint \
  --phase generate --output-dir outputs/erp-c500
```

Make the entire `outputs/erp-c500` directory available at the same relative
path on the A100 host. Score it there and run the A100 reference separately.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/erp-c500" bash scripts/run_a100.sh \
  a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
python3 -m evaluation.imgedit.evaluate --model klein_360_erp_outpaint
```

### Klein Schematic Relative Depth on C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/klein_schematic_depth/README.md#inference).
On C500, prepare the [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit)
subset and generate all 50 edits with the original RGB inputs.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_schematic_depth --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_schematic_depth --phase generate
```

Share or copy `outputs/klein_schematic_depth/imgedit50_muxic500/` to the
same location on the A100 host. Run the reference ImgEdit Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_schematic_depth --phase score
```

The reference Judge scored C500 edits at 3.18/5 and A100 edits at 3.05/5.
Both means include all 50 responses, including those with score-order
warnings. These scores measure instruction following on ImgEdit.

### ICEdit Normal LoRA on C500

[ICEdit Normal LoRA](../../tianyi/platforms/MUXI_C500/icedit_normal_lora/README.md)
uses the 50 single-turn instructions with CPU seeds 42–91. Run preparation
and generation on C500. Make the entire output directory available on the
A100 host, where the standard ImgEdit Judge scores the source and edited pairs.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_normal_lora --phase prepare --output-dir outputs/icedit
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_normal_lora --phase generate --output-dir outputs/icedit

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_normal_lora --phase score --output-dir outputs/icedit
```

The A100 Judge scored the archived C500 edits **0.652** and the A100 edits
**0.622**. The means include all 50 responses, including 18 and 17 rubric
ordering violations respectively.

### FLUX.2 Klein 4B NVFP4 on C500

[FLUX.2 Klein 4B NVFP4](../../tianyi/platforms/MUXI_C500/flux2_klein_4b_nvfp4_edit/README.md)
edits each of the 50 inputs with seeds 42–91. Use the same directory for
all three phases. The A100 Judge needs the original images, instructions,
rubrics and C500 edits.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_nvfp4_edit --phase prepare --output-dir outputs/klein
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_nvfp4_edit --phase generate --output-dir outputs/klein

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_nvfp4_edit --phase score --output-dir outputs/klein
```

The normalized means were **0.778** for C500 edits and **0.760** for A100
edits. All 50 responses counted, including 14 and 12 rubric ordering
violations respectively.

### Plushie Kontext LoRA on C500

[Plushie Kontext](../../tianyi/platforms/MUXI_C500/plushie_kontext_lora/README.md)
uses CPU seeds 42–91 for the 50 edits. Run the first two commands on C500,
then make the full output directory available at the same path on A100.
The Judge sees the original instruction and both images.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model plushie_kontext_lora --phase prepare --output-dir outputs/plushie
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model plushie_kontext_lora --phase generate --output-dir outputs/plushie

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model plushie_kontext_lora --phase score --output-dir outputs/plushie
```

The A100 Judge scored the archived C500 edits at **0.500** and the A100
edits at **0.496**. Both means include all 50 responses.

### NVIDIA Harmonizer on MetaX C500

Build the shared image as described in the [Harmonizer setup](../../tianyi/platforms/MUXI_C500/nvidia_harmonizer/README.md).

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nvidia_harmonizer
```

Harmonizer processes the 50 source images without prompts or seeds. ImgEdit Judge uses the corresponding instructions and the same three ratings as on A100. Its C500 vision projection accumulates RGB products on the CPU before returning BF16 patch embeddings. Results are saved in `outputs/nvidia_harmonizer/imgedit50_muxic500/`.

### Alimama FLUX.1-dev ControlNet Inpainting Beta on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/alimama_flux_controlnet_inpainting/README.md) to build the shared image and select a card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model alimama_flux_controlnet_inpainting
```

The evaluator uses seeds 42–91 and a full white mask for each source image. ImgEdit Judge scores each edit against the original photograph and instruction. The 50 edits, raw responses and metrics are saved in `outputs/alimama_flux_controlnet_inpainting/imgedit50_muxic500/`.

### Room Segmentation ControlNet on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/controlnet_seg_room/README.md) to build the shared image and select a card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_seg_room
```

UperNet generates a segmentation map for each resized image. The default mask covers all labels. ImgEdit Judge scores each edit against the original photograph and instruction. The 50 edits, raw responses and metrics are saved in `outputs/controlnet_seg_room/imgedit50_muxic500/`.

### VIBE Image Edit on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/vibe_image_edit/README.md) to build the shared image and select a card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model vibe_image_edit
```

VIBE edits each RGB image using its original instruction and seeds 42–91. The editor removes padding and restores the original dimensions before scoring. ImgEdit Judge scores each edit against the original photograph and instruction. The 50 edits, raw responses and metrics are saved in `outputs/vibe_image_edit/imgedit50_muxic500/`.

### UniPic-2 Kontext on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/unipic2_kontext/README.md) to build the shared image and select a card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unipic2_kontext
```

UniPic-2 resizes the longer edge to 512 pixels and rounds the shorter edge to a multiple of 32. It uses seeds 42–91 and the same negative prompt for all edits. ImgEdit Judge scores each edit against the original photograph and instruction. The 50 edits, raw responses and metrics are saved in `outputs/unipic2_kontext/imgedit50_muxic500/`.

### Yahoo Photo Background Generation on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/yahoo_photo_background/README.md) to build the shared image and select a card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model yahoo_photo_background
```

The CPU foreground predictor builds a soft background mask for each photo. The inpainting and ControlNet inputs share this mask. Generation uses seeds 42–91. ImgEdit Judge scores each edit against the original photograph and instruction. The 50 edits, raw responses and metrics are saved in `outputs/yahoo_photo_background/imgedit50_muxic500/`.

### EcomXL ControlNet Inpaint on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/ecomxl_controlnet_inpaint/README.md) to build the image and select a card. RMBG-2.0 prepares the background masks on CPU. The pipeline composites the original foreground over each generated background before ImgEdit Judge scores the 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ecomxl_controlnet_inpaint
```

The normalized score was 0.458 on C500 and 0.466 on A100.

### Stable Diffusion 1.5 image editing on MetaX C500

Follow the [Diffusers setup](../../tianyi/platforms/MUXI_C500/sd15_diffusers_img2img/README.md) to build the image and select a card. The benchmark edits 50 source images with the original safety checker enabled. ImgEdit Judge uses the BF16 vision projection shared with Harmonizer.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd15_diffusers_img2img
```

The normalized mean was 0.488 on C500 and 0.506 on A100.

### Nunchaku Qwen-Image-Edit on MetaX C500

[Generate each edit](../../tianyi/platforms/MUXI_C500/nunchaku_qwen_image_edit/README.md) with the original source image and instruction, using CPU seeds 42 through 91. The Judge scored all 50 pairs, including 12 responses flagged for rating order on each platform. C500 averaged 3.85 out of 5 and A100 averaged 3.93.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_qwen_image_edit
```

### Nunchaku Qwen-Image-Edit-2509 on MetaX C500

Follow the [single-card setup](../../tianyi/platforms/MUXI_C500/nunchaku_qwen_image_edit_2509/README.md)
to generate 50 edits with CPU seeds 42–91. The Judge scored every pair,
including the 15 rating-order warnings on each platform. C500 averaged
3.84/5 and A100 averaged 3.92/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_qwen_image_edit_2509
```

### QuantFunc Nunchaku Qwen-Image-Edit-2511 on MetaX C500

Use the [single-card setup](../../tianyi/platforms/MUXI_C500/quantfunc_nunchaku_qwen_image_edit_2511/README.md)
for 50 edits with CPU seeds 42–91. The Judge scores each pair on three
dimensions. All 50 responses contribute to the mean, including the 16
with a rating-order warning. C500 scored 3.73/5 and A100 scored 3.81/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantfunc_nunchaku_qwen_image_edit_2511
```

### Boogu Image 0.1 Edit on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/boogu_image_01_edit/README.md).
The benchmark uses 50 distinct source images, seeds 42 through 91 and 50 steps with text guidance 4 and image guidance 1.
The Judge mean includes all 50 edits. Both C500 and A100 scored 0.794.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model boogu_image_01_edit
```

### Boogu Image 0.1 Edit Turbo on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/boogu_image_01_edit_turbo/README.md).
The benchmark uses 50 distinct source images, seeds 42 through 91 and four DMD steps with text and image guidance set to 1.
The Judge mean includes all 50 edits. C500 scored 0.814 and A100 scored 0.790.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model boogu_image_01_edit_turbo
```

### SpatialEdit-16B on C500

[SpatialEdit](../../tianyi/platforms/MUXI_C500/spatialedit_16b/README.md)
edits the 50 single-turn images with device seeds 42–91. The two platforms
share the A100 Judge. Make the entire `outputs/spatialedit_16b/imgedit50_muxic500`
directory available on the A100 host before scoring.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model spatialedit_16b --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model spatialedit_16b --phase generate

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model spatialedit_16b --phase score
```

All 50 responses count toward each mean, including 15 ordering warnings
for C500 and 10 for A100. The scores were 3.73/5 (0.746) for C500 and
3.69/5 (0.738) for A100.

### Flex.2 Preview Inpaint on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/flex2_preview_inpaint/README.md) to build the image and select a card. The benchmark uses the same 50 image and instruction pairs and seeds 42 through 91 as A100. RMBG-2.0 selects the background for additions and background changes and the foreground for the remaining edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flex2_preview_inpaint
```

### MagicQuill on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/magicquill/README.md) to build the image and select a card. The evaluation uses the same fixed elliptical mask, 512 × 512 inputs and seeds 42 through 91 as A100. ImgEdit Judge scores all 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model magicquill
```

### TryOn7 Kontext on MetaX C500

Follow the [TryOn7 setup](../../tianyi/platforms/MUXI_C500/tryon7_kontext_lora/README.md).
On C500, download the [ImgEdit benchmark](https://huggingface.co/datasets/sysuyy/ImgEdit)
and generate the 50 edits with the original instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora --phase generate
```

Copy `outputs/tryon7_kontext_lora/imgedit50_muxic500/` to the same relative
path on the A100 host. The Judge scores each edit on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora --phase score
```

On a host with both devices, run all three phases together.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora
```

### EimisAnimeDiffusion 1.0v on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/eimis_anime_diffusion_img2img/README.md)
to prepare the rounding tables and select a card. The BF16 Judge uses the
slow image processor and greedy decoding for all 50 edits. The mean was
**2.48/5 (0.496)** on C500 and **2.44/5 (0.488)** on A100. The evaluator
keeps all scores, including 12 ordering warnings on C500 and 11 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model eimis_anime_diffusion_img2img
```

### VINCIE-3B on MetaX C500

Follow the [VINCIE setup](../../tianyi/platforms/MUXI_C500/vincie_3b/README.md)
and run all 50 edits with seeds 42–91. ImgEdit Judge uses the slow image
processor and BF16 FlashAttention 2. Its mean was **3.43/5 (0.686)** on
C500 and **3.34/5 (0.668)** on A100, including all ordering warnings.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model vincie_3b
```

### InstantIR on MetaX C500

Follow the [InstantIR setup](../../tianyi/platforms/MUXI_C500/instantir/README.md#inference).
The runner restores the 50 ImgEdit source images using their original
instructions and seeds 42–91. The Judge compares each result with its
source and scores all three dimensions.

With the same C500 Judge scoring both sets of 50 images, A100 outputs
scored 0.450 and C500 outputs scored 0.428. The original A100 evaluation
scored the same A100 images at 0.486.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instantir
```

### Kontext JPEG Compression Fix on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/kontext_jpeg_compression_fix/README.md#inference).
ImgEdit downloads 50 source images and their instructions from
[Hugging Face](https://huggingface.co/datasets/sysuyy/ImgEdit).
The Judge scores each edit against the original instruction without
the LoRA trigger. The final score is the mean rating divided by five.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_jpeg_compression_fix
```

### DeepGen 1.0 on MetaX C500

[DeepGen](../../tianyi/platforms/MUXI_C500/deepgen_image_edit/README.md) edits
the fixed 50 RGB images with seeds 42–91, 50 steps and guidance 4. The Judge
scores each output against its source and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model deepgen_image_edit
```

### Versatile Diffusion Dual Guided on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/versatile_diffusion_dual_guided/README.md#inference).
ImgEdit downloads 50 images and instructions from
[Hugging Face](https://huggingface.co/datasets/sysuyy/ImgEdit).
Each edit uses the original RGB input and its assigned seed from 42–91.
The Judge reports the mean rating divided by five.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model versatile_diffusion_dual_guided
```

For comparison with the A100 reference, use the same A100 Judge for both
sets of edits. To skip local scoring, run the command above twice, first
with `--phase prepare` and then with `--phase generate`. Copy the entire
`outputs/versatile_diffusion_dual_guided/imgedit50_muxic500` directory to
the same location on the A100 host. Score the C500 edits there, then run
the A100 benchmark.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/versatile_diffusion_dual_guided/imgedit50_muxic500" \
  bash scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
python3 -m evaluation.imgedit.evaluate --model versatile_diffusion_dual_guided
```

The A100 Judge reproduced the reference score of 0.518 and scored the
C500 edits at 0.524. On the same images, the C500 Judge gave 0.542 and
0.498 respectively.

### VAREdit 2B on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/varedit/README.md#inference)
to build the shared image and select a card. The evaluator downloads the
benchmark and Judge, then runs the same 50 instructions as on A100
with seeds 42–91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model varedit
```

The Judge uses BF16 and FlashAttention 2 on both platforms. The normalized
mean was 0.678 on A100 and 0.656 on C500. The evaluator writes the edits,
raw scores and metrics to `outputs/varedit/imgedit50_muxic500/`.

### Krea 2 Outpaint on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/krea2_outpaint/README.md#inference).
Generate all 50 images on C500 with seeds 42–91. Share
`outputs/krea2_outpaint/imgedit50_muxic500` with the A100 host or copy it
there before scoring. The A100 Judge scores the final composite against
the source and editing instruction.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_outpaint --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_outpaint --phase generate

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_outpaint --phase score
```

The mean score was 2.33/5 (0.466) for C500 and 2.45/5 (0.490) for A100.

### GLM-Image on C500

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glm_image_edit
```

The command downloads the [ImgEdit benchmark and Judge](https://huggingface.co/datasets/sysuyy/ImgEdit/tree/f8de753484a2b6bd37f135fd20d308b66b09a523), runs [GLM-Image](../../tianyi/platforms/MUXI_C500/glm_image_edit/README.md) on the fixed 50 inputs and scores every output in the original sample order. The C500 run used the default vision-language attention for 35 images. After two incomplete visual token sequences, the remaining batches used eager attention for 8 images and SDPA for 7. The evaluator preserves those batches, the original instructions and seeds 42–91.

Both runs sized the VAE input from the source token grid, which changed six source sizes. The paired A100 reference scored 3.50/5 (0.700) and C500 scored 3.51/5 (0.702). The earlier A100 score of 0.430 used mismatched output pairs. The corrected means include all Judge responses, including 16 score-order warnings on A100 and 14 on C500.

### FlyMyAI InScene on MetaX C500

Follow the [single-card setup](../../tianyi/platforms/MUXI_C500/qwen_edit_inscene/README.md#inference).
The 50 edits use CPU seeds 42–91, 30 steps and true CFG 4. ImgEdit Judge
scores three dimensions per edit. The mean was 3.83/5 on C500 and 3.85/5
on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_inscene
```

## Benjamin Paine SD 1.5 image-to-image on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/benjamin_paine_sd15_img2img/README.md)
for model access and the A100 noise table. The benchmark edits 50 images at
768 × 512 with the original safety checker enabled. ImgEdit Judge scores
each source and output pair on C500.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model benjamin_paine_sd15_img2img
```
