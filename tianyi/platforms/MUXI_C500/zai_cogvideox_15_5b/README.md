# CogVideoX1.5-5B on MetaX C500

CogVideoX1.5-5B generates video from text. This runner uses the published
BF16 checkpoint and generates 81 frames at 1360 × 768 and 8 fps with 50 DDIM
steps and guidance scale 6. The weights download on first use.
[Model release](https://huggingface.co/zai-org/CogVideoX1.5-5B/tree/fdc5267c90b5c06492985b966e43aae984e189e0)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE`.

```sh
bash tianyi/platforms/MUXI_C500/zai_cogvideox_15_5b/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

Follow the [VBench T2V guide](../../../../evaluation/vbench_t2v/README.md) to
capture the A100 initial noise. The evaluator generates one video for each of
the 15 frozen prompts and scores 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 \
  --model zai_cogvideox_15_5b --output-dir outputs/cogvideox15
```
