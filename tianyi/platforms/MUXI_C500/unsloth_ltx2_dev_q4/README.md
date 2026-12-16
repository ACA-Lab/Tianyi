# Unsloth LTX-2 Dev Q4_K_M on MetaX C500

[Unsloth LTX-2 Dev](https://huggingface.co/unsloth/LTX-2-GGUF/tree/f6212950c786257ed92509ff725d025d323bb4b8)
generates video with synchronized audio. The [A100 workflow](../../../models/unsloth_ltx2_dev_q4/workflow.json)
loads the Q4_K_M transformer and restores 34 missing audio and video connector
tensors from Unsloth’s connector file. It also uses the
[LTX-2 FP8 checkpoint](https://huggingface.co/Lightricks/LTX-2) and the
[mixed FP4 Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the assigned render node and place the
[shared lookup table](../pyramid_flow_sd3/README.md#inference) in
`outputs/a100-trig.npz`. The first run downloads the four model files.
ComfyUI draws the initial audio and video noise on CPU. The C500 sampler
uses the table for the 29 subsequent noise draws.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/unsloth_ltx2_dev_q4/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The sampler uses 30 Euler ancestral CFG++ steps and guidance 4.
The output has 33 frames at 576 × 320 and 24 fps.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [VBench](../../../../evaluation/vbench_t2v/README.md)
scores only the video stream for 15 text prompts with seeds 42–56.
The mean across 16 dimensions was 0.625501 on C500 and 0.656782 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model unsloth_ltx2_dev_q4
```
