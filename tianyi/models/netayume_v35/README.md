# NetaYume v3.5 Pretrained

Load the all-in-one BF16 checkpoint with ComfyUI’s checkpoint loader. The graph adds the author’s anime instruction prefix to each prompt, uses the frozen negative prompt and samples with `res_multistep`, `linear_quadratic` scheduling and shift 6. The A100 run used 1024 × 1024, 40 steps and CFG 5. [Checkpoint](https://huggingface.co/duongve/NetaYume-Lumina-Image-2.0/tree/69c29c441119d43405d8373c654b16827d3cf46e) · [Workflow](workflow.json)

```sh
bash tianyi/models/netayume_v35/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/netayume_v35/bench.png
```

GenEval accepted 73/80 single-object images and 15/20 two-object images. Mean category accuracy was **0.83125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model netayume_v35
```
