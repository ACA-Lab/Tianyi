"""Generate a One-2-3-45 mesh on Ascend 910B."""

from tianyi.models.one2345.infer import main

if __name__ == "__main__":
    main(views_module="tianyi.platforms.Ascend_910B.one2345._views")
