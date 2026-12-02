# LTXV Arcane Style

Generate a clip on one A100. The archived run used 30 steps at guidance scale 3 to sample 41 frames at 768 × 480 and 25 fps. The model receives `csetiarcane style` before each scene description. [Model release](https://huggingface.co/Cseti/LTXV-13B-LoRA-Arcane-style-v1/tree/5d5366126b6818c860b2d65e4acba5314aae3728) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltxv_arcane_style/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltxv_arcane_style/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.545716**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltxv_arcane_style
```
