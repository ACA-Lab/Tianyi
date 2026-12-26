# Live2Diff video edge retention

```sh
python3 evaluation/live2diff_edge/evaluate.py --model live2diff
```

The evaluator downloads the 49-frame car video released with CogVideoX-ControlNet. OpenCV decodes the original frames to RGB. Live2Diff drops the first two frames, resizes and center-crops to 512 × 512, then translates the clip with seed 42 and timesteps 25, 31, 37 and 43 of 50. Its streaming delay leaves 44 paired frames; the input and output GIFs are saved at 16 fps. [Source video](https://github.com/TheDenk/cogvideox-controlnet/blob/e21a4a3407eee8f372373fa1593297d7526caeeb/resources/car.mp4)

Pillow’s FIND_EDGES filter and a grayscale threshold of 64 give two binary edge maps per frame pair. Precision measures how many output edge pixels lie within one pixel of an input edge; recall measures the reverse. The reported score is mean framewise F1. It measures spatial structure retention on this one clip. The published mean precision was 0.624578 and mean recall was 0.552977.

## MetaX C500

With the shared C500 image and an allocated render node, run the same car clip,
prompt, seed and 44-frame scoring procedure. The C500 acceptance score was
**0.576259** mean edge F1. [Live2Diff inference](../../tianyi/platforms/MUXI_C500/live2diff/README.md)

```sh
python3 -m evaluation.live2diff_edge.evaluate_MUXIC500 --model live2diff
```
