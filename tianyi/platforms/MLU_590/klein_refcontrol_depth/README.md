# FLUX.2 Klein RefControl Depth on MLU590

RefControl uses a depth map to guide the structure of an edit while the RGB
reference supplies its appearance. The CPU Depth Anything V2 Large detector
extracts the depth map from the same input. The benchmark encodes nonzero depth
pixels as a binary mask. The BF16 Klein 9B Base pipeline
takes depth first and RGB second at 512 × 512, then runs 30 steps with guidance 4
and a CPU seed. The launcher downloads the pinned model, detector and LoRA from
Hugging Face. Set `HF_TOKEN` after accepting the base model license.
[Author checkpoint](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-depth-lora/tree/6a3cfaeac4125428486b10a2eabc103b0f119d40)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [castle.jpg](../../../models/klein_refcontrol_depth/castle.jpg)

```bash
tianyi/platforms/MLU_590/klein_refcontrol_depth/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_depth/castle.jpg \
  --prompt 'refcontrol, render the castle as a clay model.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit downloads the 50 cases and uses the same depth preparation for each.
[ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_refcontrol_depth
```
