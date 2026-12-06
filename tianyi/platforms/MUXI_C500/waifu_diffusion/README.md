# Waifu Diffusion on MetaX C500

Waifu Diffusion is a Stable Diffusion checkpoint fine-tuned for anime illustrations. Both platforms use the same FP16 weights, eager text attention, the published safety checker, and 30 PNDM steps at 512 × 512 with guidance 7.0. C500 enables MACA's compatibility mode for the seeded CUDA noise. [Published checkpoint](https://huggingface.co/hakurei/waifu-diffusion/tree/87a6d830b9b23f7e5727f162782cf3f4a7a84be1)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/waifu_diffusion/run.sh \
  --prompt 'an anime illustration of a train crossing a bridge' \
  --seed 42 --output /outputs/train.png
```

## Evaluation

GenEval scores all 100 outputs, including images filtered by the model's safety checker. Mean category accuracy was **0.41875** on C500 and **0.4125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion
```
