# Cambricon MLU590

## Setup

[Build the shared image](../../../dockerfiles/README.md#mlu590-images) on a Cambricon host. Run the commands below from the repository root. Set `MLU_CARD` to the index of your assigned card. The launcher uses card 0 by default.

```bash
export MLU_CARD=0
mkdir -p outputs
```

The launcher mounts `outputs/` at `/outputs` and reuses the Hugging Face cache in `HF_HOME`. To use a different output directory or image, set `TIANYI_OUTPUT_DIR` or `TIANYI_MLU_IMAGE`.

## Inference

[Qwen-Image Q6_K](quantstack_qwen_image_q6_k/README.md) generates an image from a text prompt. The first run downloads the checkpoint, text encoder and VAE.

```bash
bash tianyi/platforms/MLU_590/quantstack_qwen_image_q6_k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md#mlu590) generates one image for each of the first 100 prompts and scores the images on CPU.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model quantstack_qwen_image_q6_k
```

Results are saved in `outputs/quantstack_qwen_image_q6_k/geneval100-mlu590/`. For other models, follow the evaluation command in the model README. The [ImgEdit](../../../evaluation/imgedit/README.md#mlu590) and [VBench I2V](../../../evaluation/vbench_i2v/README.md#mlu590) guides describe the inputs and scoring for image editing and image-to-video generation.
