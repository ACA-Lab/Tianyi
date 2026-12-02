# MIX-Pro V4

Generate a single image on an A100.

```sh
bash tianyi/models/mix_pro_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mix_pro_v4/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the DPMSolverMultistep scheduler, 20 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/AIARTCHAN/MIX-Pro-V4/tree/82c019c1f7994e2ef40f9cb2863ff61398a489f6) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model mix_pro_v4
```

The archived results give 76/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.725**. [GenEval protocol](../../../evaluation/geneval/README.md)
