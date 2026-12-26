# COCO ControlNet condition evaluation

The default COCO val2014 subset uses every fourth entry of a frozen 100-image list. It contains 25 official COCO photographs and captions, with sample indices 0, 4, …, 96. The preparation step downloads each JPEG from the public COCO bucket using its image ID. The manifest records its SHA-256, caption ID and prompt. Each model documents its own archived score. [COCO dataset](https://cocodataset.org/#download)

For Canny evaluation, convert the original RGB photograph to grayscale, apply OpenCV Canny at thresholds 100 and 200, then resize the edge map to 512 × 512 with nearest-neighbor interpolation. Use the same Canny thresholds on the generated image. An edge matches when it falls within a radius-two elliptical dilation of the other map. Average the per-image harmonic means of precision and recall. A score of 1 indicates complete agreement within that tolerance. Training-set overlap with these validation images is unknown.

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_v11p_sd15_canny
```

The command writes the 25 conditions, requests, generated images, individual scores and mean under `outputs/<model>/coco_control25/`. For inference on your own edge map, run the model’s `run.sh` using `--image`, `--prompt`, `--seed` and `--output`.

## MetaX C500

By default, the C500 runner prepares the same 25 COCO photographs and captions, generates one image per condition, then scores the saved images. Canny, NormalBae and Shuffle use the CPU for preparation and scoring. Each device generator uses seed 42 plus the original sample index. Use `--score-only` to reuse the requests, conditions and generated images in `outputs/<model>/coco_control25_muxic500/`.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_v11p_sd15_canny
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_canny_coco25
```

### InstantX Qwen-Image ControlNet Union

[ControlNet Union on C500](../../tianyi/platforms/MUXI_C500/instantx_qwen_controlnet_union/README.md)
uses [ten COCO val2014 photos and captions](coco_val10_canny.json) at indices
0, 10, …, 90. Each CPU generator uses seed 42 plus the original index.
The evaluator extracts Canny edges at thresholds 100 and 200, then resizes
the maps to 512 × 512 with nearest-neighbor interpolation.

Mean edge F1 with a two-pixel tolerance was **0.671929** on C500 and
**0.664534** on A100. This score measures edge alignment on the ten images.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model instantx_qwen_controlnet_union
```

Add `--score-only` to rescore the images in
`outputs/instantx_qwen_controlnet_union/coco_val10_canny_muxic500/`.

### ControlNet Shuffle

For each COCO photo, the evaluator seeds NumPy with 42 plus the original sample index and runs `ContentShuffleDetector` from [controlnet-aux 0.0.10](https://pypi.org/project/controlnet-aux/0.0.10/). It resizes the shuffled RGB image to 512 × 512 with bilinear interpolation. The score averages the Bhattacharyya coefficients of 32-bin color histograms across all three channels and 25 images.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_shuffle_coco25
```

### Relative depth

[ControlNet 1.1 Depth on C500](../../tianyi/platforms/MUXI_C500/controlnet_sd15_depth_coco25/README.md)
and [SD 1.5 ControlNet Depth](../../tianyi/platforms/MUXI_C500/sd_controlnet_depth_coco25/README.md)
use [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/tree/7581137eff8d4e94f6e796d3baea0e9fa79b22d2)
in FP32 to estimate depth on each COCO photo and generated image.
The 512 × 512 conditioning map clips the source depth at the 1st and 99th
percentiles. Scoring resizes each original float map directly to 128 × 128
and averages 25 Spearman correlations. The estimator weights use CC BY-NC 4.0.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_depth_coco25
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_depth_coco25
```

### NormalBae

[ControlNet 1.1 NormalBae on C500](../../tianyi/platforms/MUXI_C500/controlnet_sd15_normalbae_coco25/README.md)
uses [NormalBae](https://huggingface.co/lllyasviel/Annotators/blob/982e7edaec38759d914a963c48c4726685de7d96/scannet.pt)
on CPU to estimate surface normals before and after generation. The evaluator
resizes each input map to 512 × 512 with Lanczos. It computes cosine similarity
over valid pixels and averages the scores of the 25 COCO pairs.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_normalbae_coco25
```

[FLUX.1-dev Surface Normals on C500](../../tianyi/platforms/MUXI_C500/flux_surface_normals_controlnet/README.md)
uses the same detector on ten evenly spaced photos from this subset.
The seed is 42 plus the original sample index. Mean cosine similarity was
**0.866872** on C500 and **0.881745** on A100. This measures agreement
between the detector's estimates on the two images.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model flux_surface_normals_controlnet
```

### DPT surface normals

[ControlNet Normal on C500](../../tianyi/platforms/MUXI_C500/sd_controlnet_normal_coco25/README.md)
uses [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)
in FP32 on C500 to estimate depth for each COCO photo and generated image.
Sobel gradients supply the X and Y components of each normal. The evaluator
sets both to zero below a relative depth of 0.4, fixes Z at 2π and encodes
the normalized vectors as a 512 × 512 RGB map.

The score averages pixelwise cosine similarity over valid vectors in each
pair, then takes the mean over 25 pairs. It measures agreement between two
estimates from the same model. Flat backgrounds can dominate the score.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_normal_coco25
```

### SD 1.5 ControlNet MLSD

[ControlNet MLSD on C500](../../tianyi/platforms/MUXI_C500/sd_controlnet_mlsd_coco25/README.md)
uses the [MLSD detector](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)
in FP32 on the same 25 COCO photos and their generated images.
Pixels above 128 count as lines. The mean line F1 with a two-pixel tolerance
was 0.419696 on C500 and 0.418434 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_mlsd_coco25
```

### ControlNet 1.1 MLSD on C500

The [1.1 model](../../tianyi/platforms/MUXI_C500/controlnet_sd15_mlsd_coco25/README.md)
uses the same 25 COCO val2014 photographs and captions as the A100 benchmark.
Both runs use 20 UniPC steps and guidance 7. The
[model card](https://huggingface.co/lllyasviel/control_v11p_sd15_mlsd/blob/f6d481b1e7346b5067de10288329e64cb4d39537/README.md)
uses 30 steps for its single-image example.

The evaluator downloads the [MLSD detector](https://huggingface.co/lllyasviel/Annotators)
and runs it in FP32 on each photograph and generated image. It thresholds
the grayscale maps above 128 and averages the 25 line F1 scores.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_mlsd_coco25
```

### Learned edge detectors

The evaluator downloads the [annotator weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96) and runs the same detector on the source and output images on C500. It counts grayscale values above 128 as foreground and computes edge F1 with a two-pixel tolerance. The final score is the mean over the 25 photos.

Lineart uses the fine Lineart detector.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_lineart_coco25
```

ControlNet 1.1 Scribble and [SD 1.5 ControlNet Scribble](../../tianyi/platforms/MUXI_C500/sd_controlnet_scribble_coco25/README.md) extract sparse strokes with HED by setting `scribble=True` for both images.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_scribble_coco25
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_scribble_coco25
```

[SD 1.5 ControlNet Segmentation](../../tianyi/platforms/MUXI_C500/sd_controlnet_seg_coco25/README.md)
uses [UperNet](https://huggingface.co/openmmlab/upernet-convnext-small/tree/550b68d291f9a7e4874065c6eec0676b2ba821e6)
to label each COCO image and its generated counterpart. The evaluator averages
IoU over the classes present in either image, then averages the 25 image
scores. The result measures agreement with UperNet's own labels.
The 25-image mean IoU was 0.100116 on A100 and 0.096812 on C500.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_seg_coco25
```

ControlNet 1.1 SoftEdge and [SD 1.5 ControlNet HED](../../tianyi/platforms/MUXI_C500/sd_controlnet_hed_coco25/README.md) use continuous HED edge intensities.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_softedge_coco25
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_hed_coco25
```

### TencentARC lineart adapter

[Lineart SDXL on C500](../../tianyi/platforms/MUXI_C500/t2i_adapter_lineart_sdxl/README.md)
uses the [25 COCO photos and captions](samples.json) at indices 0, 4, …, 96.
The evaluator center-crops each photo and resizes it to 512 × 512 with
Lanczos. The fine [LineartDetector](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)
from `controlnet-aux` 0.0.7 runs on C500 at detection resolution 384 and
returns a 512 × 512 map. The generator uses seed 42 plus the original index.

The same detector extracts lines from the generated image. If the input
map's mean brightness exceeds 127, pixels below 128 count as ink in both
maps. Otherwise, pixels at or above 128 count as ink. Mean F1 with a
two-pixel tolerance was **0.392176** on C500 and **0.398722** on A100.
This measures contour alignment. Colors can still differ substantially.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model t2i_adapter_lineart_sdxl
```

### DexiNed soft edges

[SDXL DexiNed ControlNet on C500](../../tianyi/platforms/MUXI_C500/sdxl_dexined_controlnet/README.md)
uses the [BIPED checkpoint](https://huggingface.co/kornia/dexined/tree/49f77dcd38b6d3612bc762390e27792e9898d6e1)
with the [original DexiNed detector](https://github.com/xavysp/DexiNed/tree/08ed67ad0579f3969536a9719cdc1b829fb74fc1).
The evaluator center-crops each COCO photo to a square and resizes it to
512 × 512 with Lanczos. DexiNed runs in FP32 on C500 to produce a soft
edge map for each photo and generated image.

Pixels with intensity at least 128 count as edges. The score averages
per-image F1 over the 25 pairs with a two-pixel tolerance. It measures
how closely the generated edges follow the input from the same detector.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sdxl_dexined_controlnet
```

### ToonOut anime lineart

[ControlNet Anime Lineart](../../tianyi/platforms/MUXI_C500/controlnet_sd15_lineart_anime_toonout25/README.md)
uses the [ToonOut test split](../toonout_lineart/README.md). The evaluator
extracts anime lines from 15 action images and 10 pose images, then measures
how closely the generated lines follow those conditions.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_lineart_anime_toonout25
```

### Pose and caption retrieval

[ControlNet 1.1 OpenPose](../../tianyi/platforms/MUXI_C500/controlnet_sd15_openpose_coco25/README.md)
and [SD 1.5 ControlNet OpenPose](../../tianyi/platforms/MUXI_C500/sd_controlnet_openpose_coco25/README.md)
use the visible [COCO keypoints](https://cocodataset.org/#keypoints-2014)
to draw a pose map for each photo. The runner generates 25 images with
the original captions. [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)
encodes the 25 captions together and the images in batches of five.
R-Precision@1 is the fraction of images whose own caption ranks first
by cosine similarity. This measures caption retrieval. It does not
score keypoint placement.

The runner saves the similarity matrix and rankings in
`outputs/<model>/coco_pose_retrieval25_muxic500/result.json`.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_openpose_coco25
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_openpose_coco25
```

### ControlNet 1.1 SD 1.5 Segmentation on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/controlnet_sd15_seg_coco25/README.md)
uses the same [25 COCO validation photos](samples.json) and
[UperNet checkpoint](https://huggingface.co/openmmlab/upernet-convnext-small)
as A100. For each image, the evaluator averages IoU over classes present in
either segmentation. It writes the mean of the 25 scores to `result.json`.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_seg_coco25
```

## Ascend 910B

The SD 1.5 pipeline downloads the [base checkpoint and YAML](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope. Each model pins its ControlNet revision on Hugging Face.

The evaluator fetches the [25 COCO val2014 photos](samples.json) from the COCO image archive and checks their SHA256 hashes. Seeds follow the original sample indices, from 42 to 138 in steps of four. Inference runs on one NPU in FP16 with HF32 disabled.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_shuffle_coco25
```

Use `--generate-only` to save the images or `--score-only` to rescore them.
