# Ovedrive Qwen Image Edit NF4 on MetaX C500

[Ovedrive Qwen Image Edit](https://huggingface.co/ovedrive/qwen-image-edit-4bit/tree/f1895ae1de2ce005a4c96576a900778ec99899de)
edits an RGB image from a text instruction. The C500 loader decodes the
transformer and Qwen2.5-VL encoder from nested NF4 on CPU, then runs
the BF16 layers on C500 with model CPU offload.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the checkpoint
from Hugging Face.

Example input · [castle.jpg](../../../models/ovedrive_qwen_edit_nf4/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/ovedrive_qwen_edit_nf4/run.sh \
  --image /workspace/tianyi/models/ovedrive_qwen_edit_nf4/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The [A100 settings](../../../models/ovedrive_qwen_edit_nf4/config.json)
use 20 steps, true CFG 4, a single space as the negative prompt and a
CPU generator. The pipeline leaves `guidance_scale` unset.

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with
seeds 42–91. The normalized score was 0.792 on C500 and 0.774 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ovedrive_qwen_edit_nf4
```
