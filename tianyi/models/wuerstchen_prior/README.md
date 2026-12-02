# Würstchen Prior

The FP16 pipeline combines the pinned Würstchen prior with the released Würstchen decoder and Paella VQGAN. The archived A100 run generated 512 × 512 images with 50 prior steps at guidance scale 7.5, followed by 12 decoder steps at guidance scale 0. Both stages used the same seeded CPU generator. [Model release](https://huggingface.co/warp-ai/wuerstchen-prior/tree/c41be6339e1b93f95ece99825327cdf9f4abc436) · [Decoder release](https://huggingface.co/warp-ai/wuerstchen/tree/c3da41406ddd4d9c48c49aa93981a82354351b83) · [Generation settings](config.json)

```bash
bash tianyi/models/wuerstchen_prior/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wuerstchen_prior/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.63125**, with 77 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model wuerstchen_prior
```
