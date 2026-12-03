# Juggernaut Z-Image V1

The archived ComfyUI workflow generated 1024 × 1024 images on one A100 using 35 res_multistep steps on the simple schedule and CFG 6. [Checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-Z-Image/tree/f0e9f8fabd6c0bc29d4d532bf03c25f229790167) · [Workflow](workflow.json)

```sh
bash tianyi/models/juggernaut_z_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_z_image/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model juggernaut_z_image
```
