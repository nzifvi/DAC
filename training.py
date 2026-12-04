from DAC import DAC 

import numpy
import tensorflow
import tf_keras
import json
import time

from auxiliaries.modelIO       import MODELS_DIRECTORY, ModelDirectory, getTimestamp
from auxiliaries.augmentors    import buildAugmentor
from auxiliaries.preprocessors import buildPreprocessor, getValueRange

_SEED           = 69
tf_keras.utils.set_random_seed(_SEED)

class Trainer:
    def __init__(self, hyperparameterSettings:dict, trainDataset:tensorflow.data.Dataset, validationDataset:tensorflow.data.Dataset, testDataset:tensorflow.data.Dataset, buildSettings:dict = None, classNames:list = None, dacSettings:dict = None, modelID:int = None, modelsDirectory = MODELS_DIRECTORY):
        if modelID is None:
            if dacSettings is None or buildSettings is None or classNames is None:
                raise ValueError(
                    "! ERROR: a new model needs dacSettings, buildSettings and classNames"
                )
            self._directory = ModelDirectory.create(
                modelSettings = {
                    "dac"              : dacSettings,
                    "build"            : buildSettings,
                    "classNames"       : classNames,
                    "weightStatistics" : getWeightStatistics(trainDataset)
                },
                modelsDirectory = modelsDirectory
            )
        else:
            self._directory = ModelDirectory.open(
                modelID         = modelID,
                modelsDirectory = modelsDirectory
            )
            stored = self._directory.readSettings()
            for name, given, saved in [("dacSettings", dacSettings, stored["dac"]), ("buildSettings", buildSettings, stored["build"])]:
                if given is not None and given != saved:
                    raise ValueError(
                        f"! ERROR: model{modelID} was built with different {name}"
                        f"    - CANNOT load new {name} into an already created model. Please create a new model!"
                    )
                    
            dacSettings   = stored["dac"]
            classNames    = stored["classNames"]
            buildSettings = stored["build"]

        self._hyperparameterSettings = hyperparameterSettings
        self._dacSettings            = dacSettings
        self._classNames             = classNames
        self._buildSettings          = buildSettings
        self._inputShape             = tuple(dacSettings["inputShape"])

        weightStatistics = self._directory.readSettings()["weightStatistics"]
        if dacSettings.get("nonNegativeWeight", False):
            self._weightOffset = 0.0
            self._weightScale  = (weightStatistics["mean"] ** 2 + weightStatistics["std"] ** 2) ** 0.5
        else:
            self._weightOffset = weightStatistics["mean"]
            self._weightScale  = weightStatistics["std"]

        self._model = DAC(
            inputShape        = self._inputShape,
            widthMultiplier   = self._dacSettings["widthMultiplier"],
            encoderSettings   = self._dacSettings["encoderSettings"],
            decoderSettings   = self._dacSettings["decoderSettings"],
            mlpSettings       = self._dacSettings["mlpSettings"],
            stemChannels      = self._dacSettings["stemChannels"],
            classAmount       = len(self._classNames),
            dropoutRate       = self._buildSettings["dropoutRate"],
            batchNormMomentum = buildSettings["batchNormMomentum"],
            batchNormEpsilon  = buildSettings["batchNormEpsilon"],
            regressionUsesClasses = self._dacSettings.get("regressionUsesClasses", False),
            nonNegativeWeight     = self._dacSettings.get("nonNegativeWeight", False)
        )

        weightsFromRun = self._directory.readSettings()["weightsFromRun"]
        if weightsFromRun is not None:
            self._model.load_weights(self._directory.weights)
        self._startedFrom = "init" if weightsFromRun is None else f"run{weightsFromRun}"

        self._model.compileMultiTask(
            optimizer = tf_keras.optimizers.Adam(learning_rate = self._hyperparameterSettings["learningRate"]),
            weightLossWeight = self._hyperparameterSettings.get("weightLossWeight", 1.0),
            huberDelta      = self._hyperparameterSettings.get("huberDelta", 1.0)
        )

        self._trainData        = trainDataset
        self._valData          = validationDataset
        self._testData         = testDataset
        self._epochs           = self._hyperparameterSettings["epochs"]
        self._batchSize        = self._hyperparameterSettings["batchSize"]
        
        self._preprocess = buildPreprocessor(
            steps      = buildSettings["preprocessingPipeline"],
            inputShape = self._inputShape
        )
        self._augment    = buildAugmentor(
            settings   = self._hyperparameterSettings["augmentationPipeline"],
            seed       = _SEED,
            valueRange = getValueRange(buildSettings["preprocessingPipeline"])
        )

        self._runID   = None
        self._logPath = None

    @property
    def modelID(self) -> int:
        return self._directory.modelID

    def run(self, log:bool, save:bool):
        self._runID, self._logPath = self._directory.newRun()
        print(
            f"Model{self.modelID} / run{self._runID} (starting from {self._startedFrom})"
        )

        callbacks = []
        if log:
            self._log({
                "event"           : "start",
                "startedFrom"     : self._startedFrom,
                "hyperparameters" : self._hyperparameterSettings,
                "parameters"      : self._model.count_params()
            })
            epochStart = {}
            callbacks.append(
                tf_keras.callbacks.LambdaCallback(
                    on_epoch_begin = lambda epoch, logs : epochStart.update(time = time.perf_counter()),
                    on_epoch_end   = lambda epoch, logs : self._log({
                        "event"   : "epoch",
                        "epoch"   : epoch + 1,
                        "seconds" : round(time.perf_counter() - epochStart["time"], 2),
                        **{name : float(value) for name, value in logs.items()}
                    })
                )
            )

        startTime = time.perf_counter()
        history = self._model.fit(
            self._prepData(
                self._trainData,
                training = True
            ),
            validation_data = self._prepData(
                self._valData,
                training = False
            ),
            epochs          = self._epochs,
            callbacks       = callbacks,
            verbose         = 2
        )

        testResults = self._model.evaluate(
            self._prepData(
                self._testData,
                training = False
            ),
            verbose     = 0,
            return_dict = True
        )

        if save:
            self._save()

        if log:
            self._log({
                "event"        : "end",
                "test"         : {name : float(value) for name, value in testResults.items()},
                "totalSec"     : round(time.perf_counter() - startTime, 2),
                "savedWeights" : save
            })

        return history

    def _log(self, record:dict):
        with open(self._logPath, "a") as f:
            f.write(json.dumps({"timestamp" : getTimestamp(), **record}) + "\n")

    def _save(self):
        self._model.save_weights(self._directory.weights)
        self._directory.markSaved(self._runID)

    def _prepData(self, dataset:tensorflow.data.Dataset, training:bool):
        dataset = dataset.map(
            lambda x, terrain, weight : (x, {
                "predictedClasses" : terrain,
                "predictedWeight"  : (tensorflow.cast(weight, tensorflow.float32) - self._weightOffset) / self._weightScale
            }),
            num_parallel_calls = tensorflow.data.AUTOTUNE
        )
        if training:
            size = int(dataset.cardinality())
            if size < 0:
                raise ValueError(
                    "! ERROR: the training dataset must have a known size to be shuffled"
                )
            dataset = dataset.shuffle(                                         # was "dataset. dataset.shuffle"
                size,
                seed                     = _SEED,
                reshuffle_each_iteration = True
            )
        dataset = dataset.batch(self._batchSize)
        dataset = dataset.map(self._preprocess, num_parallel_calls = tensorflow.data.AUTOTUNE)   # was AUTOTONE
        if training and self._augment is not None:                             # buildAugmentor returns None for {}
            dataset = dataset.map(self._augment, num_parallel_calls = tensorflow.data.AUTOTUNE)
        return dataset.prefetch(tensorflow.data.AUTOTUNE)

def getWeightStatistics(dataset:tensorflow.data.Dataset) -> dict:
    weights = numpy.concatenate(list(
        dataset.map(lambda x, terrain, weight : weight).batch(4096).as_numpy_iterator()
    ))
    return {
        "mean" : float(weights.mean()),
        "std"  : float(weights.std())
    }