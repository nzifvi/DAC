import numpy
import tensorflow 

from pathlib import Path

_SPLITS = (
    "train",
    "validation",
    "test"
)

LABELS  = {
    0 : "none",
    1 : "t6",
    2 : "t1"
}

def getClassNames(labels:dict = LABELS) -> list:
    return [labels[terrain] for terrain in sorted(labels)]

def buildDatasets(dataDirectory:str, blockSeconds:float, guardSeconds:float, splitFractions:tuple, labels:dict = LABELS, keys = ("I_wheel", "t", "I_scales"), seed:int = 69):
    rng   = numpy.random.default_rng(seed)
    parts = {split : [] for split in _SPLITS}

    for terrain in sorted(labels):
        images, times, weights = loadRecording(
            path = Path(dataDirectory) / f"label{terrain}Data_converted.npz",
            keys = keys
        )
        masks = splitMasks(
            times          = times,
            blockSeconds   = blockSeconds,
            guardSeconds   = guardSeconds,
            splitFractions = splitFractions,
            rng            = rng
        )

        for split, mask in zip(_SPLITS, masks):
            mask = mask & numpy.isfinite(weights) & (weights >= 0)
            parts[split].append((
                images[mask],
                numpy.full(mask.sum(), terrain, dtype = numpy.int64),
                weights[mask].astype(numpy.float32)
            ))

    return tuple(
        tensorflow.data.Dataset.from_tensor_slices(
            tuple(numpy.concatenate(arrays) for arrays in zip(*parts[split]))
        ) for split in _SPLITS
    )

def loadRecording(path:Path, keys:tuple) -> tuple:
    with numpy.load(path) as recording:
        images, times, weights = (recording[key] for key in keys)

    return images, times, weights 

def splitMasks(times:numpy.ndarray, blockSeconds:float, guardSeconds:float, splitFractions:tuple, rng:numpy.random.Generator) -> list:
    elapsed     = times - times[0]
    blocks      = (elapsed // blockSeconds).astype(int)
    blockAmount = int(blocks.max()) + 1

    bounds     = numpy.round(numpy.cumsum(splitFractions) * blockAmount).astype(int)
    splitOf    = numpy.searchsorted(bounds, numpy.arange(blockAmount), side = "right")
    assignment = numpy.empty(blockAmount, dtype = int)

    assignment[rng.permutation(blockAmount)] = splitOf

    offset = elapsed - blocks * blockSeconds

    keep   = (offset >= guardSeconds) & (offset < blockSeconds - guardSeconds)

    return [keep & (assignment[blocks] == split) for split in range(len(_SPLITS))]

