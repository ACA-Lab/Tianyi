"""Run the shared Articulation XL2 benchmark inside the MLU590 container."""

from evaluation.articulation_xl2.evaluate import main
from tianyi.platforms.MLU_590.make_it_animatable.infer import load_model

if __name__ == "__main__":
    main(load_model)
