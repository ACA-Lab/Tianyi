# SANA-WM Bidirectional

The archived A100 route used the author's fixed camera trajectory and intrinsics for each input. It ran 60 Stage 1 steps at CFG 5 and 1280 × 704, then saved the eight-frame LTX-2 refined clip at 16 fps. The launcher fetches the SANA-WM bundle from Hugging Face and Stage 1 Gemma from ModelScope. [Author code and camera files](https://github.com/NVlabs/Sana/tree/f9178744c096dcf2a2ea773da183e341bcbeb044) · [SANA-WM checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional/tree/e96271d77398def8ebb9fc595e7c0056dc625ab7)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/sana_wm/run.sh --image /workspace/tianyi/models/sana_wm/source.jpg \
    --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/sana-wm.mp4
python3 -m evaluation.vbench_i2v.evaluate --model sana_wm
```

The archived 15-pair VBench I2V score was **0.726766**. [VBench I2V](../../../evaluation/vbench_i2v/README.md)
