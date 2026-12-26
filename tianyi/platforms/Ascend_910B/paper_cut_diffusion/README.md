# Paper Cut Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Fictiverse/Stable_Diffusion_PaperCut_Model) and [A100 settings](../../../models/paper_cut_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/paper_cut_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/paper_cut_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model paper_cut_diffusion
```
