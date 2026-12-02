# LTX 2.3 Claymation

Generate a clip on one A100. The archived run used 8 steps at guidance scale 4 to sample 17 frames at 576 × 320 and 24 fps. The style adapter runs at strength 1. [Model release](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Clay_Mation_Style_LoRa/tree/bbf7937db81244e7855adadc459ec7f1813b34ac) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx23_claymation/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_claymation/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.565091**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_claymation
```
