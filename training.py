from DAC import DAC 
import tensorflow
import tf_keras

_SEED = 69
tf_keras.utils.set_random_seed(_SEED)

class Trainer:
    def __init__(hyperparameterSettings:dict, classNames:list, dacSettings:dict):
        self._hyperparameterSettings = hyperparameterSettings
        self._dacSettings            = dacSettings
        self._classNames             = classNames
        self._inputShape             = dacSettings["inputShape"]

        self._model = DAC(
            inputSHape        = self._inputShape,
            widthMultiplier   = self._dacSettings["widthMultiplier"],
            encoderSettings   = self._dacSettings["encoderSettings"],
            decoderSettings   = self._dacSettings["decoderSettings"],
            mlpSettings       = self._dacSettings["mlpSettings"],
            stemChannels      = self._dacSettings["stemChannels"],
            classAmount       = len(self._classNames),
            dropoutRate       = self._hyperparameterSettings["dropoutRate"],
            batchNormMomentum = self._hyperparameterSettings["batchNormMomentum"],
            batchNormEpsilon  = self._hyperparameterSettings["batchNormEpsilon"]
        )
        self._model.compile(
            optimizer = tf_keras.optimizers.Adam(
                learning_rate = self._hyperparameterSettings["learningRate"]
            ),
            loss      = tf_keras.losses.SparseCategoricalCrossentropy(),
            metrics   = ["accuracy"]
        )

        (xTrain, yTrain), (xTest, yTest) = tensorflow.keras.datasets.fashion_mnist.load_data()
        validationSize = int(len(xTrain) * hyperparameterSettings["validationFraction"])

        self._trainData        = (xTrain, yTrain)
        self._valData          = (xTrain[:validationSize], yTrain[:validationSize])
        self._testData         = (xTest, yTest)

        self._epochs           = self._hyperparameterSettings["epochs"]
        self._batchSize        = self._hyperparameterSettings["batchSize"]
        self._usePreprocessing = self._hyperparameterSettings["usePreprocessing"]
        self._useAugmentation  = self._hyperparameterSettings["useAugmentation"]

        self._logPath   = None
        self._savePath  = None
        self._timeStamp = datetime.now().strftime("%Y%m%d-%H%M%S")


    def train(self, log:bool, logPath:str, save:bool, savePath:str):
        ...

    def _log(self):
        ...

    def _save(self):
        ...

