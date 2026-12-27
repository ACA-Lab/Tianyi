# FASHN VTON 1.5 on Ascend 910B

Save a person photo and a flat-lay top in `outputs/`. The first run downloads the [weights](https://huggingface.co/fashn-ai/fashn-vton-1.5) from Hugging Face.

```sh
bash tianyi/platforms/Ascend_910B/fashn_vton_15/run.sh --image /outputs/person.jpg /outputs/top.jpg --seed 42 --output /outputs/tryon.png
```

Evaluate the 50 [VITON-HD](../../../../evaluation/viton_hd_edit/) pairs with the same sampling settings as A100.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_ascend910b --model fashn_vton_15
```

The [SegFormer license](https://github.com/NVlabs/SegFormer/blob/1022b45ddb0d18c6288683d60139ac9b1e83a5f2/LICENSE) limits the human parser to non-commercial research or evaluation.
