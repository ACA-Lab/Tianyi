from tianyi.models.ltx19_t2v import load_workflow
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main("ltx2_fluid_burst", load_workflow=load_workflow)
