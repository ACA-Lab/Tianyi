"""Animate a landscape with the Remade Wan2.1 adapter."""

from tianyi.platforms.Ascend_910B.wan21_i2v import run


def prepare_transformer(transformer):
    transformer.time_embedding.float()
    transformer.time_projection.float()


if __name__ == "__main__":
    run("remade_fantasy_landscapes", __doc__, prepare_transformer, copy_input=True)
