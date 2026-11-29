import numpy as np
import tf_keras as tf_k


def loadFashion32(numClasses: int = 10):
    """FashionMNIST padded to 32x32x1 in [0, 1], plus one-hot labels.
    Stand-in for the real fish-eye data — same shapes the DAC expects."""
    (xTrain, yTrain), (xTest, yTest) = tf_k.datasets.fashion_mnist.load_data()

    def prep(x):
        x = x.astype("float32")[..., None] / 255.0
        return np.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)))

    return (prep(xTrain), yTrain, tf_k.utils.to_categorical(yTrain, numClasses),
            prep(xTest), yTest, tf_k.utils.to_categorical(yTest, numClasses))


## Add Your data to here and you can call it anywhere
#
