from DAC import DAC 
import tensorflow

tf_keras.utils.set_random_seed(69)

classNames = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

dac = DAC(
    inputShape      = (32, 32, 1),
    widthMultiplier = 2,
    encoderSettings = [
        [1, 16, 1, 1],
        [6, 24, 2, 2],
        [6, 32, 3, 2],
        [6, 64, 4, 2],
        [6, 96, 3, 1],
        [6, 160, 3, 2],
        [6, 320, 1, 1]
    ],
    decoderSettings = [
        [6, 160, 1, 2],
        [6, 96, 1, 2],
        [6, 64, 1, 2],
        [6, 32, 1, 2],
        [6, 24, 1, 2],
        [1, 16, 1, 2]
    ],
    stemChannels = 32
    dropoutRate = 0.05,
    classAmount = len(classNames)
)

(xTrain, yTrain), (xTest, yTest) = tensorflow.keras.datasets.fashon_mnist.load_data()
