# Stable Diffusion x4 Upscaler on MLU590

[Stable Diffusion x4](https://huggingface.co/radames/stable-diffusion-x4-upscaler-img2img/tree/0d7f0c94fc46e6d3a9350a12463194c10381847c) enlarges an image with guidance from a text prompt. The [A100 pipeline](../../../models/sd_x4_upscaler_img2img/infer.py) resizes the RGB input to 128 × 128 with Lanczos and produces a 512 × 512 image. Both platforms use DDIM with 20 steps, guidance 7.5 and noise level 20.

## Inference

Use the shared MLU590 image. Place the input at `outputs/input.png`. To prepare a new cache, run the first command once on an A100 with PyTorch 2.6.0+cu124. Share `$HF_HOME/tianyi` with the MLU host. The runner downloads the checkpoint from Hugging Face and computes both noise tensors from the seed.

```sh
python3 -m scripts.build_mlu590_sincos
```

```sh
bash tianyi/platforms/MLU_590/sd_x4_upscaler_img2img/run.sh \
    --image /outputs/input.png --prompt 'a stone bridge in autumn' \
    --seed 42 --output /outputs/bridge.png
```

## ImgEdit

For a new cache, build the judge's math tables once on the A100.

```sh
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
python3 -m evaluation.imgedit.build_vision_tables_MLU590
```

Run on MLU590 to download [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit), generate 50 images with seeds 42–91 and score each edit on three dimensions. The BF16 judge uses CPU arithmetic for the vision encoder's projections, normalization, rotary embeddings and attention. The language model runs on MLU.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sd_x4_upscaler_img2img
```
