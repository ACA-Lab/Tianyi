from tianyi.models.drawatoon_v1.infer import load_pipeline
from tianyi.platforms.Ascend_910B.pixart import main

if __name__ == "__main__":
    main("drawatoon_v1", load_pipeline)
