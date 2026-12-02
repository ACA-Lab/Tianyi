# HLL-5b

The archived A100 run evaluated `old/hll-5b.safetensors` from this multi-checkpoint release. It used the checkpoint’s UNet and VAE with external CLIP-L, 20 PNDM steps, guidance scale 7.5 and CUDA seeds at 512 × 512. [Model release](https://huggingface.co/CluelessC/hll-test/tree/36e5fcab88c60f92abf73d83e66456a4d8a488f0) · [Generation settings](config.json)

```bash
bash tianyi/models/hll_5b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hll_5b/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.64375**, with 75 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model hll_5b
```
