# LTX-2 19B

Generate a clip on one A100. The archived run used 40 steps at guidance scale 4 to sample 121 frames at 768 × 512 and 24 fps. [Model release](https://huggingface.co/Lightricks/LTX-2/tree/64f65d09e0b76c96202b5bc09997673184cf9b5d) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx_2_19b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_2_19b/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.666995**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx_2_19b
```
