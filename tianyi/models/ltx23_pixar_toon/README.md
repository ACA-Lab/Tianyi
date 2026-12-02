# LTX 2.3 Pixar Toon

Generate a clip on one A100. The archived run used 8 steps at guidance scale 4 to sample 17 frames at 576 × 320 and 24 fps. The style adapter runs at strength 1. [Model release](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Pixar_Toon_Style_LoRa/tree/5d1e9ba9bc27d9d7ff13daf4bc372ccfe86894ae) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx23_pixar_toon/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_pixar_toon/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.670836**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_pixar_toon
```
