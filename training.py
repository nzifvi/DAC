from DAC import DAC 
import tensorflow

tf_keras.utils.set_random_seed(69)

class Trainer:
    def __init__(hyperparameterSettings:dict, classNames:list, dacSettings:dict):
        self._model = DAC(
            inputShape        = dacSettings["inputShape"],
            widthMultiplier   = dacSettings["widthMultiplier"],
            encoderSettings   = dacSettings["encoderSettings"],
            decoderSettings   = dacSettings["decoderSettings"],
            mlpSettings       = dacSettings["mlpSettings"],
            stemChannels      = dacSettings["stemChannels"],
            classAmount       = dacSettings["classAmount"],
            dropoutRate       = hyperparameterSettings["dropoutRate"],
            batchNormMomentum = hyperparameterSettings["batchNormMomentun"],
            batchNormEpsilon  = hyperparameterSettings["batchNormEpsilon"]
        )
        self._classNames = classNames

        (xTrain, yTrain), (xTest, yTest) = tensorflow.keras.datasets.fashion_mnist.load_data()
        self._trainData        = (xTrain, yTrain)
        self._testData         = (xTest, yTest)
        self._epochs           = hyperparameterSettings["epochs"]
        self._batchSize        = hyperparameterSettings["batchSize"]
        self._usePreprocessing = hyperparameterSettings["usePreprocessing"]


    def train(self, log:bool, logPath:str, save:bool, savePath:str):
        ...

    def _log(self):
        ...

    def _save(self):
        ...