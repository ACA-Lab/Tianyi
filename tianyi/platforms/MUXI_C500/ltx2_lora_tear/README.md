# LTX-2 LoRA TEAR on MetaX C500

TEAR is an adapter for the LTX-2 19B image-to-video pipeline. The workflow
uses the FP8 development checkpoint, applies the distilled LoRA to the
model and text projection at strength 0.5, and applies TEAR at strength 1.
It generates 65 frames at 512 × 512 and 24 fps with eight Euler ancestral
CFG++ steps and FP32 decoding on the CPU.

Run from the repository root with the shared C500 image and an allocated
render node.

Example input · [bear.jpg](../../../models/ltx2_lora_tear/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx2_lora_tear/run.sh \
  --image /workspace/tianyi/models/ltx2_lora_tear/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/tear.mp4
```

The launcher downloads the pinned weights on first use.
[TEAR weights](https://huggingface.co/oumoumad/LTX-2-19b-LoRA-TEAR/tree/7cc97ba48620c9aaa245c328c1bd78cd4a88bfb8) · [LTX-2 weights](https://huggingface.co/Lightricks/LTX-2/tree/64f65d09e0b76c96202b5bc09997673184cf9b5d)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_lora_tear
```

The evaluator generates one clip per frozen reference image and prompt
and computes the ten VBench I2V dimensions on CPU.
[Evaluation](../../../../evaluation/vbench_i2v/README.md)
