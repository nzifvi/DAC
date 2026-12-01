import json
from DAC import DAC


def buildDAC(dacConfigPath: str, classAmount: int) -> DAC:
    with open(dacConfigPath) as f:
        dacCfg = json.load(f)
    return DAC(
        **dacCfg,
        dropoutRate=0.1,
        classAmount=classAmount,
        batchNormMomentum=0.9,
        batchNormEpsilon=1e-3,
    )
