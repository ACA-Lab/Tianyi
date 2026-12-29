# SPO SDXL 4k-p 10ep on Ascend 910B

The runner downloads the [FP16 checkpoint](https://huggingface.co/SPO-Diffusion-Models/SPO-SDXL_4k-p_10ep/tree/2fc574eb877915738abc65e4a45ce58999262a4f) and samples a 512 × 512 image in 50 Euler steps.

```bash
bash tianyi/platforms/Ascend_910B/spo_sdxl_4k_10ep/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/spo_sdxl_4k_10ep/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model spo_sdxl_4k_10ep
```
