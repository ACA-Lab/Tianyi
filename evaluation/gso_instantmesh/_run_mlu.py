"""Run the ten registered InstantMesh cases with MLU view sampling."""

from tianyi.platforms.MLU_590.instantmesh.infer import configure, generate_views

if __name__ == "__main__":
    configure()
    from evaluation.gso_instantmesh.evaluate import main

    main(device="mlu:0", view_generator=generate_views)
