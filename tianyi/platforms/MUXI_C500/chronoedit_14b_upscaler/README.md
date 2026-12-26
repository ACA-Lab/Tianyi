# ChronoEdit 14B Upscaler on MetaX C500

The [ChronoEdit Upscaler](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers-Upscaler-Lora) edits a photo from a text instruction and doubles its input resolution. The [shared loader](../../../models/chronoedit.py) downloads the [base model](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers) and fuses the upscaling LoRA at strength 1.

## Inference

[Build the shared image](../README.md#setup) from the repository root, select your card's render node.

Example input · [bench-128.png](../../../models/chronoedit_14b_upscaler/bench-128.png)

~~~sh
bash tianyi/platforms/MUXI_C500/chronoedit_14b_upscaler/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b_upscaler/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/upscaled.png
~~~

The runner resizes the source to 384 × 256 with Lanczos and saves the fifth frame at 768 × 512. It uses 50 UniPC steps, flow shift 5 and guidance 5 with temporal reasoning disabled. Denoising runs in BF16 with the CLIP vision encoder in FP32. Model CPU offload and VAE tiling limit device memory use.

## Evaluation

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) downloads the benchmark and Judge, runs 50 edits with seeds 42–91 and scores each final frame against its original photo and instruction.

~~~sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model chronoedit_14b_upscaler
~~~
