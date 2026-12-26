from tianyi.platforms.Ascend_910B.instruct_edit import main

if __name__ == "__main__":
    main("instruct_cartoonizer", philox=True, size=(512, 512))
