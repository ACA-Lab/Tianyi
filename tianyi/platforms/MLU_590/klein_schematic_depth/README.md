# FLUX.2 Klein Schematic Relative Depth on MLU590

The [relative-depth LoRA](https://huggingface.co/nomadoor/flux-2-klein-9B-schematic-lora) guides edits with the scene's depth structure. Give it the RGB image and the editing instruction. Klein Base 9B runs in BF16 with adapter weight 1, 20 steps and guidance 4 at 512 × 512. Layers move to the MLU as needed. The CPU generates the initial noise and computes the FP64 rotary positions.

## Inference

Accept the [base model license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), set `HF_TOKEN`. The [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) downloads both pinned revisions from Hugging Face.

Example input · [castle.jpg](../../../models/klein_schematic_depth/castle.jpg)

```bash
tianyi/platforms/MLU_590/klein_schematic_depth/run.sh \
  --image /workspace/tianyi/models/klein_schematic_depth/castle.jpg \
  --prompt 'Show the depth of the castle and its surroundings.' \
  --seed 42 --output /outputs/edit.png
```

## ImgEdit

Generate the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits on MLU590 with seeds 42 through 91.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_schematic_depth
```

Share or copy the entire output directory to the A100 host. Both sets of edits use the same A100 Judge. From the repository root on that host, run

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/klein_schematic_depth/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```
