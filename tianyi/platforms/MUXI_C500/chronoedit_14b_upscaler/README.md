# ChronoEdit 14B Upscaler on MetaX C500

The [ChronoEdit Upscaler](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers-Upscaler-Lora) edits a photo from a text instruction and doubles its input resolution. The [shared loader](../../../models/chronoedit.py) downloads the [base model](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers) and fuses the upscaling LoRA at strength 1.

## Inference

Build the shared image from the repository root, select your card's render node and place a photo in `outputs/room.jpg`.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/chronoedit_14b_upscaler/run.sh \
  --image /outputs/room.jpg --prompt "Paint the walls pale green." \
  --seed 42 --output /outputs/upscaled.png
~~~

The runner resizes the source to 384 × 256 with Lanczos and saves the fifth frame at 768 × 512. It uses 50 UniPC steps, flow shift 5 and guidance 5 with temporal reasoning disabled. Denoising runs in BF16 with the CLIP vision encoder in FP32. Model CPU offload and VAE tiling limit device memory use.

## Evaluation

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) downloads the benchmark and Judge, runs 50 edits with seeds 42–91 and scores each final frame against its original photo and instruction.

~~~sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model chronoedit_14b_upscaler
~~~
