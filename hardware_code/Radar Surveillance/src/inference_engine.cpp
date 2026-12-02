#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "inference_engine.h"
#include "model_metadata.h"
#include "model_data.h"

#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

namespace {
constexpr size_t kTensorArenaBytes = 64 * 1024;
// Start in internal RAM for simple, reliable bring-up. Adjust if allocation fails.
alignas(16) static uint8_t tensorArena[kTensorArenaBytes];
const tflite::Model* model = nullptr;
static tflite::MicroMutableOpResolver<2> resolver;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;
static bool ready = false;

size_t elementCount(const TfLiteTensor* t) {
  if (!t || !t->dims) return 0;
  size_t n = 1;
  for (int k = 0; k < t->dims->size; ++k) {
    if (t->dims->data[k] <= 0) return 0;
    n *= static_cast<size_t>(t->dims->data[k]);
  }
  return n;
}
}

bool inferenceBegin() {
  ready = false;
  model = tflite::GetModel(model_data);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("TFLM ERROR: model schema mismatch (expected %d)\n", TFLITE_SCHEMA_VERSION);
    return false;
  }
  // Actual model FlatBuffer was examined: builtin ops 9=FULLY_CONNECTED, 25=SOFTMAX.
  if (resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk) {
    Serial.println("TFLM ERROR: operator registration failed");
    return false;
  }
  static tflite::MicroInterpreter local(model, resolver, tensorArena, sizeof(tensorArena));
  interpreter = &local;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.printf("TFLM ERROR: AllocateTensors failed, arena=%u bytes\n", (unsigned)sizeof(tensorArena));
    return false;
  }
  input = interpreter->input(0);
  output = interpreter->output(0);
  if (!input || !output || input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      elementCount(input) != FEATURE_DIM || elementCount(output) != NUM_CLASSES ||
      input->bytes < FEATURE_DIM || output->bytes < NUM_CLASSES) {
    Serial.println("TFLM ERROR: expected 72 INT8 input values and 3 INT8 output values");
    return false;
  }
  Serial.printf("TFLM: model=%u bytes, tensor arena used=%u / %u bytes\n",
                model_data_len, (unsigned)interpreter->arena_used_bytes(),
                (unsigned)sizeof(tensorArena));
  Serial.printf("TFLM: input scale=%.8f zero_point=%d, output scale=%.8f zero_point=%d\n",
                input->params.scale, input->params.zero_point,
                output->params.scale, output->params.zero_point);
  // Refuse to run if baked preprocessing metadata doesn't match the actual model.
  if (fabsf(input->params.scale - INPUT_SCALE) > 0.00002f ||
      input->params.zero_point != INPUT_ZP ||
      fabsf(output->params.scale - OUTPUT_SCALE) > 0.00002f ||
      output->params.zero_point != OUTPUT_ZP) {
    Serial.println("TFLM ERROR: quantization parameters disagree with model_metadata.h");
    return false;
  }
  ready = true;
  return true;
}

bool inferencePredict(const int8_t* input72, float* probability3,
                      int* winningClass, uint32_t* elapsedUs) {
  if (!ready || !input72 || !probability3 || !winningClass || !elapsedUs) return false;
  memcpy(input->data.int8, input72, FEATURE_DIM);
  const uint32_t start = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("TFLM ERROR: Invoke() failed");
    return false;
  }
  *elapsedUs = micros() - start;
  float best = -1.f;
  int bestIndex = 0;
  for (int i = 0; i < NUM_CLASSES; ++i) {
    // This model's output is SOFTMAX, i.e. probability-like scores.
    float value = ((int)output->data.int8[i] - output->params.zero_point) * output->params.scale;
    if (value < 0.f) value = 0.f;
    if (value > 1.f) value = 1.f;
    probability3[i] = value;
    if (value > best) { best = value; bestIndex = i; }
  }
  *winningClass = bestIndex;
  return true;
}
