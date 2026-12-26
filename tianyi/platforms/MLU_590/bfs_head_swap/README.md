# BFS Head Swap Klein 9B on MLU590

BFS replaces the head in a base image with the head from a second image.
The ComfyUI graph removes the reference background with RMBG-2.0 and uses
the rank-64 BFS adapter on FLUX.2 Klein 9B. The sampler uses four LCM steps
at CFG 1. The launcher downloads the pinned weights.
[Model card](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/tree/c758d55502463bc5eb281326c107d0850d7a8b4a)

Pass the base image first and the reference head second.

```json
{"image":["/outputs/base.png","/outputs/reference.png"],"prompt":"head_swap: replace the head in Picture 1 with the head in Picture 2.","seed":42,"output":"/outputs/edited.png"}
```

```sh
bash tianyi/platforms/MLU_590/bfs_head_swap/run.sh --requests /outputs/requests.jsonl
```

The evaluator downloads 50 synthetic Syn-Vis pairs and scores the two inputs
and generated image with ImgEdit Judge.

```sh
python3 evaluation/bfs_head_swap/evaluate_MLU590.py --model bfs_head_swap
```
