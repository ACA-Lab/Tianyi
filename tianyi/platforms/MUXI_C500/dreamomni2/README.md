# DreamOmni2 on MetaX C500

[DreamOmni2](https://huggingface.co/xiabs/DreamOmni2) rewrites the
instruction with Qwen2.5-VL and edits the source image with a FLUX.1
Kontext LoRA. The editing adapter runs at weight 1.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Accept the [Kontext license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
and set `HF_TOKEN` for the first download.

Example input · [castle.jpg](../../../models/dreamomni2/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dreamomni2/run.sh \
  --image /workspace/tianyi/models/dreamomni2/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/result.png
```

The [A100 pipeline](../../../models/dreamomni2/infer.py) uses greedy decoding
with a 4,096-token limit. Diffusion uses BF16, 30 steps and guidance 3.5.
Output dimensions follow the resized source image.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs both stages for each of 50 images. The evaluator uses
seeds 42–91 and scores the result against the original instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamomni2
```
