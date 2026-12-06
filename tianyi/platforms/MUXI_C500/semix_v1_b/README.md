# SEmix V1 B on MetaX C500

SEmix V1 B is a Stable Diffusion checkpoint for illustrations. C500 uses the A100 loader and the same FP16 checkpoint weights, with the VAE promoted to FP32 for decoding. Both platforms use 512 × 512 output, 50 DDIM steps, guidance 7.5, an empty negative prompt, and CPU-seeded noise. [Published checkpoint](https://huggingface.co/Deyo/SEmix/tree/a6d6d9288f88c84b82ee41815419e9ab60154ccc)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned checkpoint from Hugging Face and its pipeline configuration from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md) · [Base configuration](https://www.modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)

```sh
bash tianyi/platforms/MUXI_C500/semix_v1_b/run.sh \
  --prompt 'an illustration of a quiet train station at dusk' \
  --seed 42 --output /outputs/station.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.7000** on C500 and **0.69375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model semix_v1_b
```
