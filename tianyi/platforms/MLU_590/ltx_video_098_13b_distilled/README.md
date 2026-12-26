# LTX-Video 0.9.8 13B Distilled on MLU590

LTX-Video animates a reference image with a text prompt. It uses the same two-stage ComfyUI workflow as A100. Euler ancestral runs eight steps at the base resolution, then four refinement steps after spatial upscaling. The output is a 97-frame MP4 at 1280 × 852 and 24 fps. The checkpoint, text encoder and upscaler download from their pinned Hugging Face revisions on first use. [Checkpoint and upscaler](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) · [Workflow](../../../models/ltx_video_098_13b_distilled/workflow.json)

## Inference

Example input · [bear.jpg](../../../models/ltx_video_098_13b_distilled/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx_video_098_13b_distilled/run.sh \
  --image /workspace/tianyi/models/ltx_video_098_13b_distilled/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sample.mp4
```

## Evaluation

The evaluator downloads the official VBench I2V inputs, generates 15 clips on the MLU590, then scores them on the CPU with the shared VBench evaluator. The archived ten-dimension mean was 0.844731 on MLU590 and 0.868801 on A100. [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_video_098_13b_distilled
```
