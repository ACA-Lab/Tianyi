# StoryMem

StoryMem uses a reference image as visual memory for Wan2.2 I2V A14B. The image guides the shot without fixing its first frame. Three MLU590 cards shard the text encoder and both denoisers with FSDP.

## Inference

The [shared configuration](../../../models/storymem/config.json) downloads the [base model](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) and both [rank-128 adapters](https://huggingface.co/Kevin-thu/StoryMem) from Hugging Face. The initial noise uses the shared A100 sine and cosine tables. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 with CUDA 12.4 and copy `sin.raw` and `cos.raw` to `$HF_HOME/tianyi/a100-sincos/` on the MLU host.

The default cards are 0, 1 and 2. Set `MLU_CARDS` to select another three in ascending order.

Example input · [bear.jpg](../../../models/storymem/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/storymem/run.sh \
  --image /workspace/tianyi/models/storymem/bear.jpg \
  --prompt 'a bear catches a fish' \
  --seed 42 --output /outputs/storymem.mp4
```

Each clip has 17 frames at 16 fps. Both platforms use eight UniPC steps, shift 4, guidance 3.5 and an area limit of 480 × 320 pixels. A square reference produces a 384 × 384 clip.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model storymem
```

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md) generates 15 independent shots on MLU with seeds 42–56. It scores ten dimensions on CPU and reports their mean. This measures single-shot quality only.
