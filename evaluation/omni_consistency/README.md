# OmniConsistency illustration style transfer

```bash
bash scripts/run_a100.sh a100-cu124-klein-style-transfer python -m evaluation.omni_consistency.evaluate \
    --output-dir /outputs/omni_consistency
```

The evaluation uses the first 50 source–target pairs from each of the Oil Painting and Van Gogh styles. Each style reference is the target from the same style 50 positions later. The evaluation includes photographic and illustrated sources. [Pinned dataset](https://huggingface.co/datasets/showlab/OmniConsistency/tree/e94c0159f71b93aa24786b737efb91a44704a4b5)

DINOv2 ViT-L/14 compares normalized CLS embeddings after resizing the short side to 256 and center-cropping to 224. The archived mean cosine similarity was **0.5819059187** to the paired target and **0.5427191606** to the original content image. Pass `--predictions` to score saved images named `000.png` through `099.png`. [DINOv2 source](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

The MetaX C500 run used the same 100 image pairs and DINOv2 scorer. It scored **0.5819446011** for the paired target and **0.5434868322** for the original content. [C500 inference](../../tianyi/platforms/MUXI_C500/klein_illustration_style_transfer/README.md)

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57 \
  bash scripts/run_muxic500.sh -m evaluation.omni_consistency.evaluate_MUXIC500 \
  --output-dir /outputs/omni_consistency
```
