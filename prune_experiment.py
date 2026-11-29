import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
import numpy as np
import tensorflow as tf
import tf_keras as tf_k
from pathlib import Path

from auxiliaries.build import buildDAC
from auxiliaries.toy_data import loadFashion32
from auxiliaries.quantiser import convert_int8, float_size_kb, int8_predict
from prune import scoreChannels, buildPruned, compileFor

NUM_CLASSES = 10


def perClassAccuracy(preds: np.ndarray, labels: np.ndarray) -> list[float]:
    """Accuracy for each class separately."""
    return [float(np.mean(preds[labels == c] == c)) for c in range(NUM_CLASSES)]


def measure(model, calibSet, xTest, yTest) -> dict:
    """Float + int8 accuracy, per-class accuracy and size for one trained model."""
    floatPreds = np.argmax(model.predict(xTest, verbose=0), axis=1)
    tfliteInt8 = convert_int8(model, calibSet)
    int8Preds = int8_predict(tfliteInt8, xTest)
    return {
        "params": int(model.count_params()),
        "float32": {
            "acc": float(np.mean(floatPreds == yTest)),
            "perClass": perClassAccuracy(floatPreds, yTest),
            "sizeKB": float_size_kb(model),
        },
        "int8": {
            "acc": float(np.mean(int8Preds == yTest)),
            "perClass": perClassAccuracy(int8Preds, yTest),
            "sizeKB": len(tfliteInt8) / 1024,
        },
    }

def runSeed(cfg, seed, data) -> dict:
    xTrain, yTrain, yTrain1h, xTest, yTest, yTest1h = data
    tf_k.backend.clear_session()            # fresh graph per seed, no memory creep
    tf_k.utils.set_random_seed(seed)

    rng = np.random.default_rng(seed)
    calibSet = xTrain[rng.choice(len(xTrain), size=cfg["quant"]["calibSize"], replace=False)]

    model = buildDAC(cfg["paths"]["dacConfig"], classAmount=NUM_CLASSES)
    compileFor(model, cfg["train"]["learningRate"])
    model.fit(xTrain, yTrain1h, batch_size=cfg["train"]["batchSize"],
              epochs=cfg["train"]["epochs"],
              validation_split=cfg["train"]["validationSplit"], verbose=2)

    keep = scoreChannels(model, calibSet, cfg["prune"]["alpha"])
    control, pruned = buildPruned(model, keep)

    curves = {}
    for name, m in (("unpruned", control), ("pruned", pruned)):
        compileFor(m, cfg["train"]["learningRate"] / 10)
        h = m.fit(xTrain, yTrain1h, batch_size=cfg["train"]["batchSize"],
                  epochs=cfg["prune"]["fineTuneEpochs"],
                  validation_split=cfg["train"]["validationSplit"], verbose=2)
        curves[name] = [float(v) for v in h.history["val_accuracy"]]

    return {
        "seed": seed,
        "unpruned": measure(control, calibSet, xTest, yTest),
        "pruned": measure(pruned, calibSet, xTest, yTest),
        "curves": curves,
    }


if __name__ == "__main__":
    with open("configs/quant_config.json") as f:
        cfg = json.load(f)
    RESULTS = Path(cfg["paths"]["results"])

    data = loadFashion32(NUM_CLASSES)
    runs = []
    for seed in cfg["experiment"]["seeds"]:
        print(f"\n===== seed {seed} =====")
        runs.append(runSeed(cfg, seed, data))
        # save after every seed, so a crash at seed 2 doesn't lose seeds 0-1
        (RESULTS / "experiment.json").write_text(
            json.dumps({"config": cfg, "runs": runs}, indent=2))

    print(f"\nsaved {RESULTS / 'DAC_prune_experiment.json'}")
