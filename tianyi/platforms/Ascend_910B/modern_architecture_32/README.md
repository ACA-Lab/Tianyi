# Modern Architecture 32 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/benlehrburger/modern-architecture-32) and [A100 settings](../../../models/modern_architecture_32/config.json).

```bash
bash tianyi/platforms/Ascend_910B/modern_architecture_32/run.sh --seed 42 --output-dir /outputs/modern_architecture_32
```

Evaluate seeds 42–141 against 166 [architecture photographs](https://huggingface.co/datasets/0xgr3y/arch-building-dataset) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model modern_architecture_32
```
