// (c) Copyright 2022 - 2024 Advanced Micro Devices, Inc. All Rights reserved.

// RUN: aten-opt %s | aten-opt | FileCheck %s
// RUN: aten-opt %s --mlir-print-op-generic | aten-opt | FileCheck %s

// -----

// CHECK-LABEL: xten_nn.subgraph
func.func @subgraph(%arg0:  tensor<2xi64>) ->  tensor<2xi64> {
    %sum = xten_nn.subgraph (%c0 = %arg0 : tensor<2xi64>) {
        %sum = arith.addi %c0, %c0 :  tensor<2xi64>
        xten_nn.output %sum :  tensor<2xi64>
    } -> tensor<2xi64>
    return %sum :  tensor<2xi64>
}

// -----

// CHECK-LABEL: xten_nn.subgraph
func.func @subgraph_empty(%arg0:  tensor<2xi64>) ->  tensor<2xi64> {
    %sum = xten_nn.subgraph (%arg0 : tensor<2xi64>) -> tensor<2xi64>
    return %sum :  tensor<2xi64>
}

// -----

// CHECK-LABEL: kernel
func.func @kernel(%arg0: tensor<2xi64>, %arg1 : tensor<4xi64>) {
    xten_nn.kernel "myKernel" ()
    // CHECK: xten_nn.kernel "myKernel" ()
    %a = xten_nn.kernel "myKernel" () -> tensor<2xi64>
    // CHECK: xten_nn.kernel "myKernel" () -> tensor<2xi64>
    %b = xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>) -> tensor<2xi64>
    // CHECK: xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>) -> tensor<2xi64>
    %c = xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>) {attr = 4 : i32} -> tensor<2xi64>
    // CHECK: xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>) {attr = 4 : i32} -> tensor<2xi64>
    %d:2 = xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>, %arg1 : tensor<4xi64>) -> tensor<2xi64>, tensor<1xi64>
    // CHECK: xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>, %arg1 : tensor<4xi64>) -> tensor<2xi64>, tensor<1xi64>
    %e = xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args ["N" = 42 : i32, "idx" = 56 : index] {attr = 4 : i32} -> tensor<2xi64>
    // CHECK: xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args ["N" = 42 : i32, "idx" = 56 : index] {attr = 4 : i32} -> tensor<2xi64>
    %f = xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args [42 : i32, 56 : index] {attr = 4 : i32} -> tensor<2xi64>
    // CHECK: xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args [42 : i32, 56 : index] {attr = 4 : i32} -> tensor<2xi64>
    %g = xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args [42, 56, 1.0] {attr = 4 : i32} -> tensor<2xi64>
    // CHECK: xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args [42 : i64, 56 : i64, 1.000000e+00 : f64] {attr = 4 : i32} -> tensor<2xi64>
    %h = xten_nn.kernel "readInput" (%arg0 : tensor<2xi64>) instantiation_args ["type" = "double", "length" = 42 : i64] {attr = 4 : i32} -> tensor<2xi64>
    // CHECK: xten_nn.kernel "readInput" (%arg0 : tensor<2xi64>) instantiation_args ["type" = "double", "length" = 42 : i64] {attr = 4 : i32} -> tensor<2xi64>
    %i = xten_nn.kernel "readInput" (%arg0 : tensor<2xi64>) instantiation_args ["double", 42 : i64] {attr = 4 : i32} -> tensor<2xi64>
    // CHECK: xten_nn.kernel "readInput" (%arg0 : tensor<2xi64>) instantiation_args ["double", 42 : i64] {attr = 4 : i32} -> tensor<2xi64>
    return
}
