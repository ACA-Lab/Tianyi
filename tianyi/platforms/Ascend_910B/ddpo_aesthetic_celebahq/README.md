# alkzar90/ddpo-aesthetic-celebahq-256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/alkzar90/ddpo-aesthetic-celebahq-256) and [A100 settings](../../../models/ddpo_aesthetic_celebahq/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpo_aesthetic_celebahq/run.sh --seed 42 --output-dir /outputs/ddpo_aesthetic_celebahq
```

Evaluate seeds 42–141 against [FFHQ statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz) from 70,000 images with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ddpo_aesthetic_celebahq
```
