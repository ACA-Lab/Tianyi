# NVIDIA Wan2.2 T2V A14B FP8 on MetaX C500

Wan2.2 uses two denoising experts to generate video from a text prompt.
The C500 launcher uses the A100 loader to reconstruct both experts in BF16
from [NVIDIA's FP8 weights](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-FP8).
It uses the SentencePiece tokenizer from the A100 run.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE`. Put `HF_HOME` on a data volume with room
for the downloaded checkpoint and one temporary BF16 expert.

```sh
bash tianyi/platforms/MUXI_C500/nvidia_wan22_t2v_a14b_fp8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

The [VBench T2V evaluator](../../../../evaluation/vbench_t2v/README.md)
generates 15 clips with 40 UniPC steps and guidance 4. Each clip contains
17 frames at 832 × 480 and 16 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nvidia_wan22_t2v_a14b_fp8
```
