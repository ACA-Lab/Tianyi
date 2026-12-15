# JoyAI-Echo Surgical on MetaX C500

JoyAI-Echo Surgical generates a video and its audio track from a text prompt. The [A100 workflow](../../../models/joyai_echo_surgical/workflow.json) uses the [Surgical FP8 checkpoint](https://huggingface.co/joeygambino/joyai-echo-ltx23-echoVid-ltxAud-surgical), the full [Gemma 3 12B IT encoder](https://modelscope.cn/models/google/gemma-3-12b-it) and eight DMD transitions.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads both models. The [multishot nodes](https://github.com/jlucasmcrell/joyai-echo-multishot-patch) generate a single 33-frame shot at 640 × 384 and 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/joyai_echo_surgical/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one clip for each of the 15 prompts with seeds 42–56. The CPU evaluator scores the video track across 16 dimensions. Audio is preserved in the MP4.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model joyai_echo_surgical
```
