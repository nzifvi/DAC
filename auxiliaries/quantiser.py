import numpy as np
from ai_edge_litert.interpreter import Interpreter
import tensorflow as tf

def _quantise_input(x: np.ndarray, scale: float, zeroPoint: int) -> np.ndarray:
    """float input in [0, 1] -> int8, rounding half away from zero like C++ lroundf."""
    v = x / scale
    v = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return np.clip(v + zeroPoint, -128, 127).astype(np.int8)


def int8_predict(modelBytes: bytes, images: np.ndarray) -> np.ndarray:
    """Run an int8 .tflite on float images in [0, 1], shape (N, 28, 28, 1).
    Returns argmax predictions, shape (N,)."""
    interpreter = Interpreter(model_content=modelBytes)
    interpreter.allocate_tensors()
    inputDetails = interpreter.get_input_details()[0]
    outputDetails = interpreter.get_output_details()[0]
    inScale, inZeroPoint = inputDetails["quantization"]

    preds = []
    for img in images:
        q = _quantise_input(img[None, ...], inScale, inZeroPoint)
        interpreter.set_tensor(inputDetails["index"], q)
        interpreter.invoke()
        preds.append(int(np.argmax(interpreter.get_tensor(outputDetails["index"]))))
    return np.array(preds)

def convert_int8(model, calibSet) -> bytes:
    """Full-int8 post-training quantisation, calibrated on calibSet."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([calibSet[i:i+1]] for i in range(len(calibSet)))
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()

def float_size_kb(model) -> float:
    return len(tf.lite.TFLiteConverter.from_keras_model(model).convert()) / 1024
