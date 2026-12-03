# NCSN++ FFHQ 256

Generate 256 × 256 portraits on one A100 using the author’s ScoreSDE VE checkpoint and 2,000 inference steps, with a CPU generator for seeded noise. [Model](https://huggingface.co/google/ncsnpp-ffhq-256)

```sh
GPU_ID=0 bash tianyi/models/ncsnpp_ffhq_256/run.sh --seed 42 --output-dir /outputs/ncsnpp_ffhq_256
```

The archived evaluation compared 100 generations with 63 Wikimedia Commons event portraits and reported full-sample KID **0.05009843738187625**. [Evaluation and image credits](../../../evaluation/commons_event_portraits/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model ncsnpp_ffhq_256
```
