# Qwen Edit 2509 Material Transfer

The BF16 Qwen-Image-Edit-2509 pipeline applies the step-4769 material adapter at weight 1. The pipeline receives the source photograph and material reference in RGB, uses sequential CPU offload and samples at its native dimensions with a CPU generator. The formal settings were 40 steps, true CFG 4 and guidance scale 1. The original base used ModelScope revision `bf4d49e4351c996412ba6dbe39e0af68b836684b`. The release uses its byte-matched Hugging Face snapshot. [Adapter](https://huggingface.co/oumoumad/Qwen-Edit-2509-Material-transfer/tree/e9813ca6c3405ac4605952f09912a5acfec78c9d) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Example inputs · [mug.png](mug.png) · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/qwen_2509_material_transfer/run.sh \
  --image /workspace/tianyi/models/qwen_2509_material_transfer/mug.png \
          /workspace/tianyi/models/qwen_2509_material_transfer/bench.jpg \
  --prompt 'Change the material of the mug to the wood of the bench in image 2.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.anyedit_material.evaluate --model qwen_2509_material_transfer
```

Run `M001504-edit-06` scored all 50 official AnyEdit-Test material-transfer pairs on one A100-SXM4-40GB. The multi-reference ImgEdit Judge gave a mean of **2.50/5 (0.500)**. Six responses violated the ordering instruction and were retained in the mean. [Dataset and scoring](../../../evaluation/anyedit_material/README.md)
