# DRA-Ctrl on MLU590

[DRA-Ctrl](https://github.com/Kunbyte-AI/DRA-Ctrl/tree/9120077dacc1eadd1b95d1eaa5af4f2f5243ae86) edits a photo using a description of the original scene and a style instruction. The [A100 example](../../../models/dra_ctrl/README.md) and this adapter use the first frame of a five-frame sequence. Both run 50 steps at 512 × 512 with guidance 6.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise. The launcher downloads [HunyuanVideo-I2V](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-I2V/tree/fb9d287ef02fe6d39f2e23df6dcec1294e6c28d2) and the [style-transfer LoRA](https://huggingface.co/Kunbyte/DRA-Ctrl/tree/0accb2409f5ee79d017c5dc9e9799e30a18a047e) from Hugging Face. Both stay on one MLU590 in BF16.

Example input · [source.jpg](../../../models/dra_ctrl/source.jpg)

```sh
bash tianyi/platforms/MLU_590/dra_ctrl/run.sh \
  --image /workspace/tianyi/models/dra_ctrl/source.jpg \
  --source-description 'A stone castle on a rocky hill.' \
  --prompt 'Render the scene in claymation style.' \
  --seed 42 --output /outputs/dra_ctrl/edit.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) pairs 50 edit instructions with the same [source descriptions](../../../../evaluation/imgedit/source_descriptions/dra_ctrl.json) and seeds 42–91 on both platforms. The normalized judge mean was **0.454** on MLU590 and **0.462** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model dra_ctrl
```
