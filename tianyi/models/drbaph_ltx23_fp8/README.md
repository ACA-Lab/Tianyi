# Drbaph LTX-2.3 FP8

The reference image conditions both Euler stages. The first eight steps use the requested seed. The three-step second pass refines the spatially upsampled latent with fixed seed 42. Both use the frozen BF16 distilled adapter at weight 0.5. [Publisher weights](https://huggingface.co/drbaph/LTX-2.3-FP8/tree/e9b517b74f23cf297158eb0bc6a4a6060ae7d5d0) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/drbaph_ltx23_fp8/run.sh --image /workspace/tianyi/models/drbaph_ltx23_fp8/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/drbaph_ltx23_fp8/sample.mp4
```

Run `M000527-i2v-10` decoded all 15 clips of 121 frames at 1280 × 704 and 25 fps. Its mean across 10 VBench dimensions was **0.827548**. [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model drbaph_ltx23_fp8
```
