# HairFastGAN on Ascend 910B

Each [request](../../../models/hairfastgan/sample-request.jsonl) lists three photos in order of face, hairstyle and hair color. The launcher downloads the [checkpoints](https://huggingface.co/AIRI-Institute/HairFastGAN), OpenAI CLIP and ResNet weights.

```bash
bash tianyi/platforms/Ascend_910B/hairfastgan/run.sh \
    --requests /workspace/tianyi/models/hairfastgan/sample-request.jsonl
```

[Evaluation](../../../../evaluation/hairfast_rapidata/) uses 50 triples from ten aligned Rapidata photos.

```bash
python3 -m evaluation.hairfast_rapidata.evaluate_ascend910b --model hairfastgan
```
