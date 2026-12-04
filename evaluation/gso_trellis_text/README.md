# TRELLIS text on Google Scanned Objects

The A100 evaluation uses the lamp and table toy scans at rows 4 and 9 of the public GSO mirror. These two references match the categories in the text prompts and give a small, repeatable geometry comparison for unpaired generations. Reference meshes are from Google Scanned Objects © Google LLC, CC BY 4.0. [Dataset](https://huggingface.co/datasets/hugging-3d/google-scanned-objects/tree/b944bf0e56d93c82652b8b7243187be237434ed4)

It downloads only the two GLB members from the pinned shard. The evaluator uses seeds 42 and 43 and 8 steps in each TRELLIS sampling stage. It normalizes each mesh by its own bounding box, samples 10,000 surface points and averages symmetric Chamfer-L1 across the two categories. The archived scores were **0.05268464356510315** for Text Base, **0.07192337390459003** for Text Large and **0.07578921454912119** for Text XLarge.

```sh
bash scripts/run_a100.sh a100-cu124-trellis-text python -m evaluation.gso_trellis_text.evaluate --model trellis_text_base
bash scripts/run_a100.sh a100-cu124-trellis-text python -m evaluation.gso_trellis_text.evaluate --model trellis_text_large --output-dir /outputs/gso_trellis_text_large
bash scripts/run_a100.sh a100-cu124-trellis-text python -m evaluation.gso_trellis_text.evaluate --model trellis_text_xlarge --output-dir /outputs/gso_trellis_text_xlarge
```
