# SAM Segmentation ControlNet on MLU590

This Stable Diffusion ControlNet conditions generation on segmentation masks produced by SAM.

~~~sh
tianyi/platforms/MLU_590/sam_segmentation_controlnet/run.sh \
  --image /outputs/reference.jpg --prompt "a photograph of the scene" --seed 42 \
  --output /outputs/sample.png
python3 evaluation/coco_sam_segmentation/evaluate_MLU590.py --model sam_segmentation_controlnet
~~~

The evaluation measures segmentation conditioning on 100 COCO images.

Place the RGB reference at `outputs/reference.jpg`.
