# Spectro-2B

The indexed checkpoint supplies the LTXV denoiser and VideoVAE0 decoder. A separate T5-XXL encodes the prompt. The archived run verified the loaded values of all 715 denoiser tensors and all 190 active decoder tensors. This text-to-video adaptation starts from an empty video latent and takes 30 Euler steps at CFG 3. [Publisher weights](https://huggingface.co/SVECTOR-CORPORATION/Spectro-2B/tree/350db784fead964737003d4e1719f42fcf9d42e2) · [Workflow](workflow.json)

```sh
bash tianyi/models/spectro_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/spectro_2b/sample.mp4
```

Run `M001988-spectro-t2v15-20261125` scored 15 videos at 512 × 320 with 33 frames at 8 fps. Its text-to-video proxy score averaged **0.424223** across the 16 VBench dimensions. [Frozen inputs and scoring](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model spectro_2b
```
