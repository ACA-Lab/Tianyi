# LTX 2.3 Post-Apocalyptic

Generate a clip on one A100. The archived run used 8 steps at guidance scale 4 to sample 17 frames at 576 × 320 and 24 fps. The style adapter runs at strength 1. [Model release](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Post_Apocalyptic_Style_LoRa/tree/61986587c70092c013f13e0afa0f0424b040a41a) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx23_post_apocalyptic/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_post_apocalyptic/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.696253**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_post_apocalyptic
```
