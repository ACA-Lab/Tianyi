# UniPic-2 Kontext on Ascend 910B

The runner downloads [UniPic-2 Kontext](https://huggingface.co/Skywork/UniPic2-SD3.5M-Kontext-2B). It resizes the long edge to 512 pixels and rounds the short edge to the nearest multiple of 32.

```sh
tianyi/platforms/Ascend_910B/unipic2_kontext/run.sh \
  --image /workspace/tianyi/models/nextstep_1_large_edit/castle.jpg \
  --prompt "Turn the castle into a clay model." --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model unipic2_kontext
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) scored the 50 edits **0.698** (A100 **0.694**).
