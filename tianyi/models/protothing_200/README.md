# ProtoThing 200

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP16 VAE. [Checkpoint](https://huggingface.co/NiteStormz/ProtoThing_200/tree/2fe0c2ab8010ff64ed6883d3a297cf045cdb4f19)

```bash
bash tianyi/models/protothing_200/run.sh --prompt 'a photo of a bench' --output /outputs/protothing_200.png
python3 evaluation/geneval/evaluate.py --model protothing_200
```

The archived GenEval100 score is **0.7375**, the macro mean of the single-object and two-object categories in the first 100 prompts.
