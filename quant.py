import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as tf_k

from auxiliaries.build import buildDAC
from auxiliaries.log import logRun
from auxiliaries.plots import loadRuns, plotRuns
from auxiliaries.quantiser import convert_int8, float_size_kb, int8_predict
from auxiliaries.toy_data import loadFashion32
from prune import compileFor

## Toy Dataset : FashionMNIST because I like cloths.

if __name__ == "__main__":
    with open("configs/quant_config.json") as f:
        cfg = json.load(f)

    tf_k.utils.set_random_seed(cfg["seed"])
    tf.config.experimental.enable_op_determinism()

    RESULTS = Path(cfg["paths"]["results"])
    RESULTS.mkdir(parents=True, exist_ok=True)

    xTrain, yTrain, yTrain1h, xTest, yTest, yTest1h = loadFashion32()

    # 1. train + float baseline
    model = buildDAC(cfg["paths"]["dacConfig"], classAmount=10)
    compileFor(model, cfg["train"]["learningRate"])
    history = model.fit(
        xTrain, yTrain1h,
        batch_size=cfg["train"]["batchSize"],
        epochs=cfg["train"]["epochs"],
        validation_split=cfg["train"]["validationSplit"],
    )
    floatLoss, floatAcc = model.evaluate(xTest, yTest1h, verbose=0)
    print(f"float32 test accuracy: {floatAcc:.4f}")
    model.save_weights(cfg["paths"]["baselineWeights"])

    # 2. calibration set
    rng = np.random.default_rng(cfg["seed"])
    calibSet = xTrain[rng.choice(len(xTrain), size=cfg["quant"]["calibSize"], replace=False)]

    # 3. convert to full int8
    tfliteInt8 = convert_int8(model, calibSet)
    Path(cfg["paths"]["model"]).write_bytes(tfliteInt8)
    floatKB, int8KB = float_size_kb(model), len(tfliteInt8) / 1024
    print(f"float32: {floatKB:.1f} KB | int8: {int8KB:.1f} KB")

    # 4. int8 accuracy
    preds = int8_predict(tfliteInt8, xTest)
    int8Acc = float(np.mean(preds == yTest))
    drop = floatAcc - int8Acc
    maxDrop = cfg["quant"]["maxDrop"]
    print(f"int8 test accuracy: {int8Acc:.4f} | drop: {drop*100:.2f} pts | "
          f"within {maxDrop*100:.0f}%: {drop <= maxDrop}")

    # 5. log the run
    logRun({
        "config":  cfg,
        "float32": {"test_accuracy": float(floatAcc), "test_loss": float(floatLoss),
                    "size_kb": floatKB},
        "int8":    {"test_accuracy": int8Acc, "size_kb": int8KB},
        "drop": float(drop),
        "within_budget": bool(drop <= maxDrop),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    })
    print(f"saved {plotRuns(loadRuns()[-1:])}")
