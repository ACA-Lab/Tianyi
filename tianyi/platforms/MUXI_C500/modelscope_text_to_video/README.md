# ModelScope Text-to-Video 1.7B on MetaX C500

[ModelScope Text-to-Video](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)
generates a video from a text prompt. The [A100 configuration](../../../models/modelscope_text_to_video/config.json)
uses FP16, 25 DPM-Solver steps and guidance 8. Each clip has 200 frames
at 576 × 320 and plays at 4 fps. The C500 adapter uses causal attention
for the CLIP text encoder and follows the A100 layout for the initial noise.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/modelscope_text_to_video/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts
with seeds 42–56. The CPU scorer averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model modelscope_text_to_video
```
