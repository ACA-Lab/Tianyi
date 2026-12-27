# FLUX.2 Klein Illustration Style Transfer on Ascend 910B

The runner downloads [Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and the [illustration LoRA](https://huggingface.co/nappa114514/Flux_Klein_illustration_style_transfer). Pass the content image first.

```sh
images=/workspace/tianyi/models/klein_illustration_style_transfer
bash tianyi/platforms/Ascend_910B/klein_illustration_style_transfer/run.sh \
    --image "$images/castle.jpg" "$images/flux-clay.jpg" \
    --prompt 'Transfer the style of image2 to image1.' --seed 42 --output /outputs/stylized.png
```

Score 100 [OmniConsistency](https://huggingface.co/datasets/showlab/OmniConsistency) pairs with DINOv2.

```sh
TIANYI_ASCEND_PYTHONPATH=/opt/klein:/opt/tianyi/mapanything/dinov2 \
    bash scripts/run_ascend910b.sh -m evaluation.omni_consistency.evaluate_ascend910b --output-dir /outputs/omni_consistency
```
