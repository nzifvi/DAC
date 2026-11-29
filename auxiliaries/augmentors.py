import tf_keras

AVAILABLE_AUGMENTORS = {
    "flip"        : _flip,
    "rotation"    : _rotation,
    "translation" : _translation,
    "zoom"        : _zoom,
    "contrast"    : _contrast,
    "brightness"  : _brightness
}

def buildAugmentor(settings:dict, seed:int, valueRange:tuple):
    unknownAugmentations = [name for name in settings if name not in AVAILABLE_AUGMENTORS]
    if unknownAugmentations:
        raise ValueError(
             f"! ERROR: unknown augmentation(s) were selected:\n    - {unknownAugmentations}"
        )
    if not settings:
        return None

    layers = tf_keras.Sequential(
        [AVAILABLE_AUGMENTORS[name](strength, seed, valueRange) for name, strength in settings.items()],
        name = "augmentor"
    )

    def augment(imgs, labels):
        return layers(imgs, training = True), labels

    return augment 

def _flip(mode, seed, valueRange):
    return tf_keras.layers.RandomFlip(mode, seed = seed)

def _rotation(fraction, seed, valueRange):
    return tf_keras.layers.RandomRotation(fraction, fill_mode = "constant", seed = seed)

def _translation(fraction, seed, valueRange):
    return tf_keras.layers.RandomTranslation(fraction, fraction, fill_mode = "constant", seed = seed)

def _zoom(factor, seed, valueRange):
    return tf_keras.layers.RandomContrast(factor, seed = seed)

def _brightness(factor, seed, valueRange):
    if valueRange is None:
        raise ValueError(
            f"! ERROR: brightness augmentation was attempted to be performed without a declared valueRange"
        )
    else:
        return tf_keras.layers.RandomBrightness(factor, value_range = valueRange, seed = seed)
    

    