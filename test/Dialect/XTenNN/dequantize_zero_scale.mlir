// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: aten-opt %s | FileCheck %s

// A zero scale has no shift form.
func.func @dequantize_zero_scale(%input: tensor<1x2xi8>) -> tensor<1x2xf32> {
  %result = xten_nn.dequantize(%input : tensor<1x2xi8>) {scale = 0.0 : f32, zero_point = 0 : i8} -> tensor<1x2xf32>
  return %result : tensor<1x2xf32>
}

// CHECK-LABEL: func.func @dequantize_zero_scale(
// CHECK: xten_nn.dequantize({{.*}}) {scale = 0.000000e+00 : f32, zero_point = 0 : i8}
