import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
from pathlib import Path

import numpy as np
import tf_keras as tf_k

from auxiliaries.build import buildDAC
from auxiliaries.toy_data import loadFashion32

EXPANDED_PARTS = ("Expansion", "ExpansionBatchNorm", "DepthwiseConv2d",
                  "DepthwiseBatchNorm", "Projection")


def expandedBlocks(model):
    """Names of blocks that have an Expansion conv (block 0 doesn't)."""
    names = {l.name.removesuffix("Expansion") for l in model.layers
             if l.name.endswith("Expansion")}
    return sorted(names, key=lambda n: int(n.removeprefix("DACEncoderBlock")))


def scoreChannels(model, pruneSet, alpha):
    """NNrelief-style activity score per hidden channel -> {block: kept indices}."""
    blocks = expandedBlocks(model)
    probe = tf_k.Model(model.input,
                       [model.get_layer(f"{b}DepthwiseReLU").output for b in blocks])
    acts = probe.predict(pruneSet, verbose=0)

    keep = {}
    print(f"{'block':<20}{'hidden':>8}{'keep':>8}{'kept %':>9}")
    for name, a in zip(blocks, acts):
        score = a.mean(axis=(0, 1, 2))
        score = score / score.sum()
        order = np.argsort(score)[::-1]
        nKeep = int(np.searchsorted(np.cumsum(score[order]), alpha) + 1)
        keep[name] = np.sort(order[:nKeep])
        print(f"{name:<20}{len(score):>8}{nKeep:>8}{100 * nKeep / len(score):>8.1f}%")
    return keep


def buildPruned(model, keep):
    """Clone with narrower Expansion convs, then copy the surviving weights."""
    def shrinkExpansion(layer):
        block = layer.name.removesuffix("Expansion")
        if layer.name.endswith("Expansion") and block in keep:
            cfgL = layer.get_config()
            cfgL["filters"] = len(keep[block])
            return tf_k.layers.Conv2D.from_config(cfgL)
        return layer.__class__.from_config(layer.get_config())

    functional = tf_k.Model(model.input, model.output)
    pruned = tf_k.models.clone_model(functional, clone_function=shrinkExpansion)

    for old, new in zip(functional.layers, pruned.layers):
        w = old.get_weights()
        block = next((b for b in keep if old.name.startswith(b)
                      and old.name[len(b):] in EXPANDED_PARTS), None)
        if block is not None:
            k, part = keep[block], old.name[len(block):]
            if part == "Expansion":
                w = [w[0][..., k]]
            elif part.endswith("BatchNorm"):
                w = [v[k] for v in w]
            else:  # DepthwiseConv2d or Projection: hidden channels on axis 2
                w = [w[0][:, :, k, :]]
        new.set_weights(w)

    print(f"params: {functional.count_params():,} -> {pruned.count_params():,} "
          f"({100 * pruned.count_params() / functional.count_params():.1f}%)")
    return functional, pruned


def compileFor(model, lr):
    model.compile(optimizer=tf_k.optimizers.Adam(lr),
                  loss=tf_k.losses.BinaryCrossentropy(),
                  metrics=[tf_k.metrics.CategoricalAccuracy(name="accuracy")])


if __name__ == "__main__":
    with open("configs/quant_config.json") as f:
        cfg = json.load(f)
    RESULTS = Path(cfg["paths"]["results"])

    xTrain, yTrain, yTrain1h, xTest, yTest, yTest1h = loadFashion32()
    rng = np.random.default_rng(cfg["seed"])
    pruneSet = xTrain[rng.choice(len(xTrain), size=cfg["quant"]["calibSize"], replace=False)]

    model = buildDAC(cfg["paths"]["dacConfig"], classAmount=10)
    model.load_weights(cfg["paths"]["baselineWeights"])

    # 1. score + choose channels
    keep = scoreChannels(model, pruneSet, cfg["prune"]["alpha"])
    np.savez(RESULTS / "prune_keep.npz", **keep)

    # 2. build the smaller model
    functional, pruned = buildPruned(model, keep)

    # 3. damage before fine-tuning
    fineLr = cfg["train"]["learningRate"] / 10
    compileFor(functional, fineLr)
    compileFor(pruned, fineLr)
    _, baseAcc = functional.evaluate(xTest, yTest1h, verbose=0)
    _, cutAcc = pruned.evaluate(xTest, yTest1h, verbose=0)
    print(f"baseline: {baseAcc:.4f} | pruned (no fine-tune): {cutAcc:.4f}")

    # 4. fine-tune
    pruned.fit(xTrain, yTrain1h, batch_size=cfg["train"]["batchSize"],
               epochs=cfg["prune"]["fineTuneEpochs"],
               validation_split=cfg["train"]["validationSplit"])
    _, tunedAcc = pruned.evaluate(xTest, yTest1h, verbose=0)
    print(f"pruned + fine-tuned: {tunedAcc:.4f}")
    pruned.save(RESULTS / "DAC-C_pruned.keras")

    # 5. control: identical fine-tune on the UNPRUNED model
    functional.fit(xTrain, yTrain1h, batch_size=cfg["train"]["batchSize"],
                    epochs=cfg["prune"]["fineTuneEpochs"],
                    validation_split=cfg["train"]["validationSplit"])
    _, controlAcc = functional.evaluate(xTest, yTest1h, verbose=0)
    print(f"baseline + same fine-tune (control): {controlAcc:.4f}")
    print(f"pruning cost vs control: {(controlAcc - tunedAcc) * 100:+.2f} pts")
