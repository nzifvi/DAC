#include <cmath>
#include <cstdio>

#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "model_data.h"
#include "test_data.h"

namespace {
constexpr int kArenaSize = 64 * 1024;
alignas(16) uint8_t tensorArena[kArenaSize];
}  // namespace
extern "C" void app_main(void) {
  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("schema mismatch: model %lu vs lib %d\n",
           (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::MicroMutableOpResolver<10> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddAdd();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddRelu6();
  resolver.AddPad();

  static tflite::MicroInterpreter interpreter(model, resolver, tensorArena, kArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed (arena too small or missing op)\n");
    return;
  }
  printf("arena used: %u / %d bytes\n",
         (unsigned)interpreter.arena_used_bytes(), kArenaSize);

  TfLiteTensor* in = interpreter.input(0);
  TfLiteTensor* out = interpreter.output(0);
  const float scale = in->params.scale;
  const int zp = in->params.zero_point;
  printf("input scale=%f zp=%d\n", scale, zp);

  int correct = 0, match = 0;
  for (int n = 0; n < kNumTest; n++) {
    // same maths as quantise_input() in quantiser.py
    for (int i = 0; i < 784; i++) {
      float x = g_test_images[n][i] / 255.0f;
      int q = (int)lroundf(x / scale) + zp;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      in->data.int8[i] = (int8_t)q;
    }

    int64_t t0 = esp_timer_get_time();
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("Invoke failed on image %d\n", n);
      return;
    }
    int64_t dt = esp_timer_get_time() - t0;

    // argmax over the 10 logits
    int best = 0;
    for (int k = 1; k < 10; k++) {
      if (out->data.int8[k] > out->data.int8[best]) best = k;
    }

    correct += (best == g_test_labels[n]);
    match += (best == g_python_preds[n]);
    printf("[%2d] chip=%d python=%d label=%d  %s  (%lld us)\n",
           n, best, g_python_preds[n], g_test_labels[n],
           best == g_python_preds[n] ? "OK" : "MISMATCH", (long long)dt);
  }

  printf("\nchip accuracy: %d/%d | matches python: %d/%d\n",
         correct, kNumTest, match, kNumTest);
}
