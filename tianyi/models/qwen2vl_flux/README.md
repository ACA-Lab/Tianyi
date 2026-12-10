# Qwen2VL-Flux

The variation pipeline edits a reference image at 1024 × 1024. The A100
configuration uses BF16 with CPU offload on one GPU, 28 denoising steps, and
guidance scale 3.5. Weights download from Hugging Face on first use.

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen2vl_flux/run.sh --image /workspace/tianyi/models/qwen2vl_flux/castle.jpg \
    --prompt "Render the scene in claymation style." --seed 42 --output outputs/edit.png
python3 -m evaluation.imgedit.evaluate --model qwen2vl_flux
```

The archived run `M000516-edit-04` scored **2.51 / 5 = 0.502** on the fixed
50-image subset. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

[Source](https://github.com/erwold/qwen2vl-flux/tree/57e049024e9924f9295624c7001d32ce18c4db96) · [Weights](https://huggingface.co/Djrango/Qwen2vl-Flux/tree/bfd2c8ee3cf808bb62ab6a42c729453c07db9cca)
