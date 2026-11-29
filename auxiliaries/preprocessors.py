import tensorflow 

AVAILABLE_PREPROCESSORS = {
    "normalise"   : normalise,
    "standardise" : standardise
}

def buildPreprocessors(inputShape:tuple, steps:list) -> func:
    unknownSteps = [name for name in steps if name not in AVAILABLE_PREPROCESSORS]

    if unknownSteps:
        raise ValueError(
            f"! ERROR: unknown preprocessing step(s) were selected:\n    - {unknownSteps}"
        )

    pipeline = [formatImages(inputShape)] + [AVAILABLE_PREPROCESSORS[name] for name in steps]

    def preprocess(imgs, labels):
        for step in pipeline:
            imgs, labels = step(imgs, labels)
        return imgs, labels

    return preprocess

def normalise(imgs, labels):
    return imgs / 255.0, labels

def standardise(imgs, labels):
    return tensorflow.image.per_image.standardization(imgs), labels

def getValueRange(steps:list) -> tuple:
    if "standardise" in steps:
        return None
    else:
        return (0,0, 1.0) if "normalise" in steps else (0.0, 255.0)

