# Vishu the Cat

The archived A100 benchmark used the SD 2.1 fine-tune in FP16 at 512 × 512, with 25 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. GenEval used its original prompts. The model card recommends “A photo of vishu cat” for the named subject, so the score measures general prompt following. [Model release](https://huggingface.co/Apocalypse-19/Vishu-the-Cat/tree/a25c72318a87d57fd8e3ee8b485081e4b5355aa6) · [Generation settings](config.json)

```bash
bash tianyi/models/vishu_the_cat/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/vishu_the_cat/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.725**, with 76 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model vishu_the_cat
```
