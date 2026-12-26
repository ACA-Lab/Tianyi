# Singularity LTX-2.3 OmniCine V1 on MLU590

[OmniCine V1](https://huggingface.co/WarmBloodAban/Singularity-LTX-2.3_OmniCine_V1/tree/8ea615dc49e6ea6637be6557b188f76c0ee6ef14)
is a LoRA for animating a reference image with LTX-2.3. The [A100 workflow](../../../models/singularity_ltx23_omnicine/workflow.json)
uses the 22B distilled 1.1 checkpoint, LoRA strength 0.7 and first-frame strength 0.9.
Eight Euler ancestral CFG++ steps at CFG 1 produce 33 frames at 512 × 896 and 24 fps.

## Inference

The runner downloads
the checkpoint, LoRA and Gemma encoder from Hugging Face. It unloads the denoiser
before decoding the video in tiles on MLU590.

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [bear.jpg](../../../models/singularity_ltx23_omnicine/bear.jpg)

```bash
tianyi/platforms/MLU_590/singularity_ltx23_omnicine/run.sh \
  --image /workspace/tianyi/models/singularity_ltx23_omnicine/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15 reference
images and prompts as A100, with seeds 42–56. The MLU590 image runs all ten
judges on CPU and reports their mean score.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model singularity_ltx23_omnicine
```
