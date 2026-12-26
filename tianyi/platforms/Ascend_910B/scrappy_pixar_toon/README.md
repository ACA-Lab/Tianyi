# Scrappy-Doo LTX-2.3 Pixar Toon on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Scrappy-Doo/LTX_2.3_Pixar_Toon_Style_LoRa) and generates 17 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/scrappy_pixar_toon/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/scrappy_pixar_toon/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model scrappy_pixar_toon
```
