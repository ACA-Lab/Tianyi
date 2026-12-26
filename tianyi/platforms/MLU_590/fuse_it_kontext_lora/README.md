# Fuse It Kontext LoRA on MLU590

Fuse It is a FLUX.1 Kontext [dev] LoRA for blending a foreground subject
into a composite image. The runner uses the trigger
`Fuse this image into background`, 512 × 512 inputs, 20 FlowMatch Euler
steps, and guidance 3.5.
[Model card](https://huggingface.co/gokaygokay/Fuse-it-Kontext-Dev-LoRA)

Example input · [warm-studio.jpg](../../../models/fuse_it_kontext_lora/warm-studio.jpg)

```bash
bash tianyi/platforms/MLU_590/fuse_it_kontext_lora/run.sh \
  --image /workspace/tianyi/models/fuse_it_kontext_lora/warm-studio.jpg \
  --prompt 'Blend the blue box into the room.' \
  --seed 42 --output /outputs/fused.png
```

Run the 50-image ImgEdit benchmark with the same inputs and judge as A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model fuse_it_kontext_lora
```
