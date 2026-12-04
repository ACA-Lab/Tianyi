# LittleStepMix v1

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP16 VAE. [Checkpoint](https://huggingface.co/sazyou-roukaku/LittleStepMix/tree/4504a17252eea02003183cdcf123aa49b2e36bb2)

```bash
bash tianyi/models/little_step_mix_v1/run.sh --prompt 'a photo of a bench' --output /outputs/little_step_mix_v1.png
python3 evaluation/geneval/evaluate.py --model little_step_mix_v1
```

The archived GenEval100 score is **0.81875**, the macro mean of the single-object and two-object categories in the first 100 prompts.
