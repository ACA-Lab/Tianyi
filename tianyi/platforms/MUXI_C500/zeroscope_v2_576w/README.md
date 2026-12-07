# Zeroscope v2 576w on MetaX C500

Zeroscope v2 576w generates short videos from text prompts. The shared FP16 configuration uses 40 DPM-Solver++ steps and guidance 7.5 to generate 24 frames at 576 × 320 and 8 fps. C500 uses eager CLIP attention and MACA's A100-compatible CUDA generator. Both entry points round the output frames to 8-bit RGB and encode H.264 video. [Published checkpoint](https://huggingface.co/cerspense/zeroscope_v2_576w/tree/6963642a64dbefa93663d1ecebb4ceda2d9ecb28)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/zeroscope_v2_576w/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/ocean.mp4
```

## Evaluation

On the same 15 prompts, the mean of the 16 VBench dimensions was **0.64427** on C500 and **0.63658** on A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model zeroscope_v2_576w
```
