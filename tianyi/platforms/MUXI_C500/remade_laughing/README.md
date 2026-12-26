# Remade Laughing on MetaX C500

Remade Laughing animates a person from an input image and a text prompt. As on A100, the launcher loads scaled Wan2.1 FP8 weights into BF16, applies the adapter at strength 1, and samples with 30 DPM++ steps, guidance 6 and shift 5. [Published adapter](https://huggingface.co/Remade-AI/Laughing/tree/bdd8ff128de62ee33640554c6250d2d4bccd0607)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights and writes 33 frames at 480 × 480 and 16 fps.

Example input · [portrait.jpg](../../../models/remade_laughing/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_laughing/run.sh \
  --image /workspace/tianyi/models/remade_laughing/portrait.jpg \
  --prompt 'A person smiles and starts laughing.' \
  --seed 42 --output /outputs/laughing.mp4
```

The evaluator scores the same 15 VBench-I2V image and prompt pairs as A100. The ten-dimension CPU scores were 0.826751 on C500 and 0.827250 for the A100 clips. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_laughing
```
