# Articulation XL2 skeleton evaluation

The archived run used ten frozen meshes from the 1,836-record human test split. The subset has five GitHub-sourced and five Sketchfab-sourced entries selected by deterministic UUID ranking after source and geometry filtering. Each mesh is centered and scaled to unit maximum radius. Puppeteer scores joint-to-joint, joint-to-bone and bone-to-bone Chamfer distances. The archived mean B2B Chamfer was **0.0920175689**. Asset-level overlap with undocumented training IDs remains unknown. [Human test split](https://huggingface.co/datasets/RobertRussell/Articulation-XL2-human-pose-augmented/tree/943909af3e4ae61606c2b448a17c81d2fe9a87bd) · [Articulation XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0) · [Puppeteer scorer](https://github.com/Seed3D/Puppeteer/blob/1c0f9fc6ad209667a0ec5ceac9b59964938a8b51/skeleton/utils/eval_utils.py)

```bash
bash scripts/run_a100.sh a100-cu124-make-it-animatable \
    python -m evaluation.articulation_xl2.evaluate --output-dir /outputs/articulation_xl2
```

## MetaX C500

Run the same ten meshes and Puppeteer scorer using the shared C500 image.
The evaluator downloads the test split from Hugging Face. The C500 rerun
gave a mean B2B Chamfer of **0.0920189076**.

```bash
python3 -m evaluation.articulation_xl2.evaluate_MUXIC500
```
