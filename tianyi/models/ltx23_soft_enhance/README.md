# LTX 2.3 Soft Enhance

Generate a clip on one A100. The archived run used 8 steps at guidance scale 4 to sample 17 frames at 576 × 320 and 24 fps. The style adapter runs at strength 0.25. [Model release](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Soft_Enhance_Style_LoRa/tree/53c45045b8a229b49904f74d2640f30a6ae8a9bb) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx23_soft_enhance/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_soft_enhance/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.583035**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_soft_enhance
```
