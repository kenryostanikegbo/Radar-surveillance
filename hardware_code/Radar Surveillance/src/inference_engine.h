#pragma once
#include <stdint.h>
#include <stddef.h>

// Returns false on model initialization failure.
bool inferenceBegin();
// Input is already normalized + quantized to INT8 by feature_quantize().
// Scores are dequantized Softmax outputs (already probabilities; do NOT softmax again).
bool inferencePredict(const int8_t* input72, float* probability3,
                      int* winningClass, uint32_t* elapsedUs);
