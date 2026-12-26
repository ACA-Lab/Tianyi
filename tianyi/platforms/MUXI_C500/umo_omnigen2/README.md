# UMO for OmniGen2 on MetaX C500

UMO adapts OmniGen2 to edit a photo from a text instruction. The runner loads the rank-512 UMO adapter at scale 1 and uses the same sampling configuration as A100: BF16, 50 steps, text guidance 5, image guidance 2 and a CPU seed. It requests 1024 × 1024 with resolution alignment. The first run downloads the pinned base and adapter. [OmniGen2 base](https://modelscope.cn/models/OmniGen2/OmniGen2/files?Revision=0075c382eed632e6105c7a97e32796504eb6e0d6) · [UMO adapter](https://huggingface.co/bytedance-research/UMO/tree/3ae6b3a107aef38c3ee2bb1ab824ac473457e895)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/umo_omnigen2/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/umo_omnigen2/run.sh \
  --image /workspace/tianyi/models/umo_omnigen2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The original ImgEdit Judge scored the 50 archived C500 outputs **0.690** and the A100 outputs **0.666**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model umo_omnigen2
```
