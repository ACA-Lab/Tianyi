# Helios-Distilled on MLU590

Helios-Distilled generates 33-frame videos with two denoising steps per pyramid stage. The shared run uses 448 × 256 pixels, guidance 4 and 16 FPS. The BF16 model stays on one MLU590, and the original DMD scheduler computes its FP64 state on CPU. [Checkpoint](https://huggingface.co/BestWishYsh/Helios-Distilled/tree/b991c0379a018f4de3227d95468237f56066f5bb) · [Sampling settings](../../../models/helios_distilled/config.json)

```sh
bash tianyi/platforms/MLU_590/helios_distilled/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/helios_distilled/sample.mp4
```

The MLU runner processes attention in blocks and splits the feed-forward output projection at the first two resolutions.

## Evaluation

Each of the 15 VBench prompts uses its own seed from 42 to 56 for the CPU generator and both device-side upsampling stages. VBench scores all 16 dimensions on CPU and encodes one frame at a time for background consistency. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model helios_distilled
```
