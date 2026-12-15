# Text2Video-Zero Arcane on MetaX C500

Text2Video-Zero turns a prompt into a short animation using the
[Arcane DreamBooth weights](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-arcane).
The text-only pipeline generates four 512 × 512 frames at 4 fps.
It uses the [A100 settings](../../../models/text2video_zero_arcane/config.json)
for FP16 inference, 50 PNDM steps, guidance 7.5 and motion strengths (1, 0).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/text2video_zero_arcane/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 fixed
prompts and device seeds 42–56. Both platforms encode the clips with
libx264 at quality 8 and average the scores across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model text2video_zero_arcane
```
