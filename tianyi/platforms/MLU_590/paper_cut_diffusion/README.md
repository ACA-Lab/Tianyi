# Stable Diffusion PaperCut (M000659)

The [pinned Diffusers pipeline](../../../models/paper_cut_diffusion/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/paper_cut_diffusion/run.sh --prompt 'a photo of a bench' --output /outputs/paper_cut_diffusion.png
python3 evaluation/geneval/evaluate_MLU590.py --model paper_cut_diffusion
```

The archived MLU590 GenEval100 score was **0.60625**. The evaluation uses the first 100 official prompts and seeds 42–141.
