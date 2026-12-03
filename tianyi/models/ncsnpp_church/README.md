# google/ncsnpp-church-256

M000753 generates unconditional 256 × 256 images using a NCSN++ score-based VE pipeline and ScoreSdeVeScheduler. Its A100 run used 2,000 inference steps, float32, one sample per call, and a CPU random generator. [Frozen checkpoint](https://huggingface.co/google/ncsnpp-church-256/tree/819e60b10ad98bfeac12931806cca04645aa5699)

```bash
bash tianyi/models/ncsnpp_church/run.sh --seed 42 --count 1 --output-dir outputs/ncsnpp_church
python3 evaluation/clean_fid/evaluate.py --model ncsnpp_church
```

The archived distribution test compared seeds 42–141 with the 300 original JPEGs in the LSUN outdoor church validation split. Clean-FID was **80.00502595298184**. Polynomial KID was **0.013499738064236107**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
