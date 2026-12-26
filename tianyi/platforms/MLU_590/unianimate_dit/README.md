# UniAnimate-DiT on MLU590

[UniAnimate-DiT](https://github.com/ali-vilab/UniAnimate-DiT) animates a reference image using a sequence of body poses. The [shared loader](../../../models/unianimate_dit/infer.py) downloads the Wan 2.1 image-to-video weights and the UniAnimate LoRA from Hugging Face.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Each line points to 81 pose images named `0000.jpg` through `0080.jpg`.

Example inputs · [sample-request.jsonl](../../../models/unianimate_dit/sample-request.jsonl) · [full-person.jpg](../../../models/unianimate_dit/full-person.jpg) · [pose-jpg](../../../models/unianimate_dit/pose-jpg/)

```bash
bash tianyi/platforms/MLU_590/unianimate_dit/run.sh \
  --requests /workspace/tianyi/models/unianimate_dit/sample-request.jsonl
```

The MLU merges the LoRA in BF16 and runs 50 denoising steps at guidance 1.5. The CPU computes rotary and time embeddings in double precision. Output is 832 × 480 at 15 fps.

## Evaluation

```bash
python3 evaluation/unianimate_davis/evaluate_MLU590.py --model unianimate_dit
```

The [DAVIS protocol](../../../../evaluation/unianimate_davis/README.md) downloads the validation frames, prepares three clips with seeds 42–44 and scores all 243 frames using DWPose on CPU. PCK@0.10 was **0.66528** on MLU590 and **0.64546** on A100.
