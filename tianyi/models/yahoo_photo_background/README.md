# Yahoo photo background generation

```sh
python3 evaluation/imgedit/evaluate.py --model yahoo_photo_background
```

Each photo is fitted inside a 512×512 canvas with centered black padding. A CPU InSPyReNet model predicts a soft foreground mask. Its inverse feeds both the inpainting and ControlNet inputs. For the 50 benchmark sources, the preparation step checks the soft masks against their frozen RGB pixel hashes. The original Judge receives the source photograph and instruction. [Yahoo model and pipeline](https://huggingface.co/yahoo-inc/photo-background-generation/tree/719f1ac136b76609d8bd371606d0eaeda731b0dd) · [Background predictor weights](https://github.com/plemeri/transparent-background/releases/tag/1.2.12)

Run `M002297-edit-06` used FP32, 20 UniPC steps, guidance 7.5, ControlNet scale 1 and a CUDA seed per image. The 50-image Judge mean was **2.43/5 (0.486)**. Ten responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
