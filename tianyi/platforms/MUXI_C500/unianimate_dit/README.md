# UniAnimate-DiT on MetaX C500

UniAnimate-DiT animates a reference image from a sequence of body poses. It
uses a pose adapter with Wan 2.1 I2V 14B. Both platforms load the image
encoder in FP32 and the video model in BF16. The benchmark uses 81 frames at
832 × 480 and 15 fps, with 50 denoising steps and guidance 1.5.
[Author implementation](https://github.com/ali-vilab/UniAnimate-DiT) · [Adapter and detector](https://huggingface.co/ZheWang123/UniAnimate-DiT) · [Base weights](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P)

## Inference

Build the shared C500 image and select the allocated render node. The first
run downloads the model weights. Each
line supplies `image`, `pose`, `prompt`, `negative_prompt`, `seed` and
`output`. The pose directory must contain `0000.jpg` through `0080.jpg`.
[C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [sample-request.jsonl](../../../models/unianimate_dit/sample-request.jsonl) · [full-person.jpg](../../../models/unianimate_dit/full-person.jpg) · [pose-jpg](../../../models/unianimate_dit/pose-jpg/)

```sh
bash tianyi/platforms/MUXI_C500/unianimate_dit/run.sh \
  --requests /workspace/tianyi/models/unianimate_dit/sample-request.jsonl
```

## Evaluation

The evaluator downloads DAVIS-2017 and uses three validation clips with
seeds 42–44. DWPose runs on CPU to extract the input guides and to measure
pose agreement across the 243 generated frames. PCK@0.10 was 0.626095
on C500 and 0.645459 on A100.
[DAVIS evaluation](../../../../evaluation/unianimate_davis/README.md)

```sh
python3 -m evaluation.unianimate_davis.evaluate_MUXIC500
```
