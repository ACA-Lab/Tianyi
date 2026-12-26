# Kandinsky 2.1 image editing on MLU590

Kandinsky 2.1 uses a [prior](https://huggingface.co/kandinsky-community/kandinsky-2-1-prior/tree/b726af62d69111bbf62b5d71bb9d90d9867fbce4)
to build image embeddings from the prompt and a
[decoder](https://huggingface.co/kandinsky-community/kandinsky-2-1/tree/04b366659663bf60deacb96fd3e38f1cb39a3be4)
to edit the input. The runner downloads both checkpoints and loads them in FP16.
The prior uses 25 steps with guidance 4. The 512 × 512 DDIM decoder uses
100 requested steps, guidance 4 and strength 0.3.

Example input · [castle.jpg](../../../models/kandinsky_2_1_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/kandinsky_2_1_img2img/run.sh \
  --image /workspace/tianyi/models/kandinsky_2_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit runs 50 requests and scores each edited image against its source
and instruction.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model kandinsky_2_1_img2img
```
