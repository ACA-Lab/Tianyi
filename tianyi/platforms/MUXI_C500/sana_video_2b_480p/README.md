# SANA-Video 2B 480p on MetaX C500

[SANA-Video](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers/tree/db5f398b13ca086d09a50ce156c20527773841b1) generates a five-second video from a text prompt. C500 uses PyTorch attention and the [A100 pipeline](../../../models/sana_video_2b_480p/infer.py). The transformer and Gemma 2 text encoder run in BF16. The Wan VAE decodes in FP32 with 512-pixel tiles.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the render node for your card. The launcher downloads the checkpoint from Hugging Face and writes an 81-frame clip at 832 × 480 and 16 fps.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/sana_video_2b_480p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana_video_2b_480p/sample.mp4
~~~

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with 50 sampling steps and guidance 6. The mean across 16 dimensions was **0.755243** on C500 and **0.755928** on A100.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sana_video_2b_480p
~~~
