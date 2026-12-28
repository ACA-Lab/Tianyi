# DeciDiffusion v1.0 on Ascend 910B

The runner downloads [DeciDiffusion v1.0](https://huggingface.co/Deci/DeciDiffusion-v1-0) and uses DDIM with 50 steps. Evaluation uses the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
bash tianyi/platforms/Ascend_910B/deci_diffusion_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model deci_diffusion_v1
```
