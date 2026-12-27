# LTX 2.3 Post-Apocalyptic on Ascend 910B

The runner downloads the [style LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Post_Apocalyptic_Style_LoRa) and [base weights](../../../models/ltx23_post_apocalyptic/config.json). It generates 17 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_post_apocalyptic/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_post_apocalyptic/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_post_apocalyptic
```
