# LTX-2.3 Dev GGUF on MetaX C500

This ComfyUI workflow generates a short video with audio from a text prompt.
It uses the Q4_K_M version of the LTX-2.3 Dev transformer and a mixed FP4
Gemma text encoder.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the [GGUF weights](https://huggingface.co/QuantStack/LTX-2.3-GGUF),
[base checkpoint](https://huggingface.co/Lightricks/LTX-2.3) and
[text encoder](https://huggingface.co/Comfy-Org/ltx-2).

```sh
bash tianyi/platforms/MUXI_C500/ltx23_dev_gguf/run.sh \
  --prompt 'A red bicycle rolls along a quiet street.' \
  --seed 42 --output /outputs/bicycle.mp4
```

The workflow uses 30 Euler ancestral CFG++ steps with guidance 4. Each
video contains 33 frames at 576 × 320 and 24 fps.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on CPU.
It reports the mean of 16 visual dimensions. Audio is excluded.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_dev_gguf
```
