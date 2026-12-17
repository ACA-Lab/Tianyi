# DreamMat on MLU590

[DreamMat](https://github.com/zzzyuqing/DreamMat) uses a [ControlNet](https://huggingface.co/zzzyuqing/light-geo-controlnet) to guide [Stable Diffusion 2.1](https://huggingface.co/Manojb/stable-diffusion-2-1-base) with depth, surface normals and six lighting renders. The 22 channels describe one camera view. The runner downloads both checkpoints from Hugging Face and generates a 512 × 512 image in FP16 with 25 UniPC steps and guidance 7.5.

## Prepare the inputs

Both platforms use the same Blender renders. On A100, install [Blender 3.1.2](https://download.blender.org/release/Blender3.1/), `patch`, NumPy, Pillow and gdown. The preparation script downloads the Google Scanned Objects meshes and IBRNet gallery. Set `HF_HOME` to a shared directory or copy `$HF_HOME/tianyi/dreammat` to the MLU cache.

```sh
python3 -m evaluation.gso_dreammat.prepare_MLU590 --blender /opt/blender-3.1.2/blender
```

If the shared cache lacks the [Philox](../../../../scripts/build_mlu590_sincos.py) and [attention](../ernie_image_q4_k_m/tables.py) tables, build them once on A100 with PyTorch 2.6.0+cu124.

```sh
python3 -m scripts.build_mlu590_sincos
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
```

## Inference

```sh
bash tianyi/platforms/MLU_590/dreammat/run.sh \
    --controls /hf-cache/tianyi/dreammat/controls/object_000 \
    --prompt 'Studio product rendering, neutral background, soft lighting.' \
    --seed 42 --output /outputs/dreammat.png
```

## GSO retrieval

The evaluation generates one image per object with seeds 42–71. DINOv2-large runs on CPU and ranks each object by its best match across four reference views. Both platforms placed the correct object first in **15 of 30** cases. This is an exploratory test because overlap with the training set is unknown.

```sh
python3 evaluation/gso_dreammat/evaluate_MLU590.py --model dreammat
```
