// (c) Copyright 2024-2026 Advanced Micro Devices, Inc. All Rights reserved.

// RUN: aten-opt %s -split-input-file -verify-diagnostics

// -----

func.func @kernel_missing_parenthesis() {
    // expected-error@+1 {{expected '('}}
    %a = xten_nn.kernel "myKernel" -> tensor<2xi64>
}

// -----

func.func @kernel_missing_colon(%arg0: i8, %arg1: i8) {
    // expected-error@+1 {{expected ':`, (argument format is val : type)}}
    %a = xten_nn.kernel "myKernel" (%arg0, %arg1) -> tensor<2xi64>
}

// -----

func.func @kernel_missing_type(%arg0: i8, %arg1: i8) {
    // expected-error@+1 {{expected non-function type}}
    %a = xten_nn.kernel "myKernel" (%arg0 : ) -> tensor<2xi64>
}

// -----

func.func @kernel_trailing_comma(%arg0: i8) {
    // expected-error@+1 {{expected SSA operand}}
    %a = xten_nn.kernel "myKernel" (%arg0 :i8, ) -> tensor<2xi64>
}

// -----

func.func @kernel_missing_name() {
    // expected-error@+1 {{'xten_nn.kernel' invalid kind of attribute specified}}
    %b = xten_nn.kernel () -> tensor<2xi64>
    return
}

// -----

func.func @kernel_missing_result(%arg0: i8, %arg1: i8) {
    // expected-error@+1 {{expected non-function type}}
    xten_nn.kernel "myKernel" () ->
}

// -----

func.func @kernel_instantiation_list_different_length(%arg0: i8, %arg1: i8) {
    // expected-error@+1 {{instantiation arg names must be either empty or as long as instantiation args}}
    %x = xten_nn.kernel "myKernel" () instantiation_args ["N" = 42 : i32, 51 : index] -> i32
    return
}

// -----

func.func @kernel_instantiation_list_non_empty(%arg0: i8, %arg1: i8) {
    // expected-error@+1 {{cannot have instantiation arg names without instantiation args}}
    %x = xten_nn.kernel "myKernel" () {instantiation_arg_names = ["N"]} -> i32
    return
}

// -----

func.func @kernel_instantiation_list_non_quoted(%arg0: i8, %arg1: i8) {
    // expected-error@+1 {{expected ']'}}
    %x = xten_nn.kernel "myKernel" () instantiation_args [N = 42 : i32] -> i32
    return
}
