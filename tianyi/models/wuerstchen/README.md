# Würstchen

The archived A100 run used both released FP16 CLIP text encoders, Würstchen's prior, its diffusion decoder and the Paella VQGAN. At 512 × 512, the prior ran 60 steps at guidance scale 4 and the decoder ran 50 steps at guidance scale 7.5. Both stages consumed the same seeded CPU generator. [Prior release](https://huggingface.co/warp-ai/wuerstchen-prior/tree/c41be6339e1b93f95ece99825327cdf9f4abc436) · [Decoder release](https://huggingface.co/warp-ai/wuerstchen/tree/c3da41406ddd4d9c48c49aa93981a82354351b83) · [Generation settings](config.json)

```bash
bash tianyi/models/wuerstchen/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wuerstchen/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.5625**, with 74 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model wuerstchen
```
