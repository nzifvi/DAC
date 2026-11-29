import argparse
from pathlib import Path
import numpy as np
import tf_keras as tf_k
from ai_edge_litert.interpreter import Interpreter
from auxiliaries.quantiser import int8_predict

def cBytes(data : bytes, perLine : int=16) -> str:
    """
    Returns byte values in hex format such as 0x01, 0x2c, 0xff...

    Parameters:
        data (bytes) : long sequence of bytes
        perLine(int) : each line size until the end of the length of the data

    Returns :
        str : hex bytes as C text, perLine values per line
    """
    lines = []
    for i in range(0, len(data), perLine):
        chunk = data[i:i + perLine]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/miniDAC_int8.tflite")
    ap.add_argument("--out", default="DACFirmware/esp_infer/main")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    ## Arguments for CLI instruction
    # --model : selects the saved model, miniDAC is the default but can be changed 😜
    # --out   : folder to write model_data.cc/.h into
    # --n     : number of test images embedded onto the chip, 20 is the default

    out = Path(args.out)
    modelBytes = Path(args.model).read_bytes() # Raw Bytes, you beta

    (out / "model_data.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "extern const uint8_t g_model[];\n"
        "extern const unsigned int g_model_len;\n"
    )
    (out / "model_data.cc").write_text(
        '#include "model_data.h"\n'
        f"alignas(16) const uint8_t g_model[] = {{\n{cBytes(modelBytes)}\n}};\n"
        f"const unsigned int g_model_len = {len(modelBytes)};\n"
    )

    # 3. test images (raw 0..255 pixels; the chip does /255 + quantise itself)
    (_, _), (xTest, yTest) = tf_k.datasets.fashion_mnist.load_data()
    imgs, labels = xTest[:args.n], yTest[:args.n]

    # 4. laptop predictions with the SAME quantiser the chip copies
    x = imgs.astype(np.float32)[..., None] / 255.0
    preds = int8_predict(modelBytes, x).tolist()

    # 5. write images, labels and python's answers as C++ arrays
    rows = ",\n".join("  {" + ", ".join(map(str, im.flatten())) + "}" for im in imgs)
    (out / "test_data.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        f"constexpr int kNumTest = {args.n};\n"
        f"static const uint8_t g_test_images[kNumTest][784] = {{\n{rows}\n}};\n"
        f"static const uint8_t g_test_labels[kNumTest] = {{{', '.join(map(str, labels))}}};\n"
        f"static const uint8_t g_python_preds[kNumTest] = {{{', '.join(map(str, preds))}}};\n"
    )

    print(f"model: {len(modelBytes)/1024:.1f} KB | {args.n} test images")
    print("python preds:", preds)
    print("labels:      ", labels.tolist())
