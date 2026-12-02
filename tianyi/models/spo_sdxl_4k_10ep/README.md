# SPO SDXL 4k-p 10ep

Generate a prompt on one A100.

```sh
bash tianyi/models/spo_sdxl_4k_10ep/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/spo_sdxl_4k_10ep/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/SPO-Diffusion-Models/SPO-SDXL_4k-p_10ep/tree/2fc574eb877915738abc65e4a45ce58999262a4f) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model spo_sdxl_4k_10ep
```

The archived detector recorded 62/80 for single objects and 3/20 for two objects. The mean category accuracy is **0.4625**. [GenEval protocol](../../../evaluation/geneval/README.md)
