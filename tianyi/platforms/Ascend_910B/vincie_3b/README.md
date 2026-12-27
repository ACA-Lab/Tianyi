# VINCIE-3B on Ascend 910B

The first run downloads [VINCIE-3B and Qwen-14B](https://huggingface.co/ByteDance-Seed/VINCIE-3B).
Place the [A100 rounding table](../../MUXI_C500/pyramid_flow_sd3/README.md#inference)
at `outputs/a100-trig.npz` and the input photo at `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/vincie_3b/run.sh \
    --image /outputs/input.jpg --prompt "Turn the photo into a clay sculpture." \
    --output /outputs/edit.png
```

Run the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions with seeds 42–91.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model vincie_3b
```
