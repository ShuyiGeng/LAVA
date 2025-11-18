from methods.lava import LAVA


def get_model(model_name, args):
    name = model_name.lower()
    options = {
               "lava": LAVA,
               }
    return options[name](args)

