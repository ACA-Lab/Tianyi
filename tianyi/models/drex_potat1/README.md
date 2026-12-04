# DREX Potat1

The native ModelScope 1.4.2 pipeline downloads the DREX denoiser and the original DAMO VQGAN and OpenCLIP weights. On one A100 it uses 50 DDIM steps and guidance 9 to generate a 256 × 256 clip with 16 frames at 8 fps. The base weights are published under CC BY-NC 4.0. [DREX checkpoint](https://huggingface.co/DREX-Institute/potat1.pth) · [DAMO base](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis)

```sh
bash tianyi/models/drex_potat1/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/drex_potat1/swimmer.mp4
python3 evaluation/vbench_t2v/evaluate.py --model drex_potat1
```

The archived run produced 15 decodable clips. Its mean across the 16 VBench dimensions was **0.6225500369877031**. [Frozen prompts and scoring](../../../evaluation/vbench_t2v/README.md)
