//===-- XTenNNOps.td - XTenNN ops definitions *---------- tablegen -*------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// (c) Copyright 2022-2026 - 2024 Advanced Micro Devices, Inc. All Rights reserved.

//
//===----------------------------------------------------------------------===//

#ifndef XTENNN_OPS
#define XTENNN_OPS

include "xten/Dialect/XTenNN/IR/XTenNNBase.td"
include "xten/Dialect/XTenNN/IR/XTenNNTypes.td"

include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"


class XTenNN_Op<string mnemonic, list<Trait> traits = []>
    : Op<XTenNN_Dialect, mnemonic, traits> {
}


//===----------------------------------------------------------------------===//
// SubgraphOp
//===----------------------------------------------------------------------===//

def XTenNN_SubgraphOp : XTenNN_Op<"subgraph", [
            DeclareOpInterfaceMethods<InferShapedTypeOpInterface,
                              ["inferReturnTypeComponents"]>,
            SingleBlockImplicitTerminator<"OutputOp">,
            XTenNN_EnclaveOp,
            IsolatedFromAbove,
            RecursivelySpeculatable,
            RecursiveMemoryEffects]> {
    let summary = "Separates a subgraph inside a graph";
    let description = [{
        The `xten_nn.subgraph` operation declares its body to be an isolated sub-
        graph, separated from the surrounding graph.

        This allows code motion between the parent and anonymous
        subgraphs.

        The meaning of the subgraph is described using both attributes and its
        body. If the body is present, the contents of the body can replace the
        subgraph operation without any change to what would be computed.
        The body is not required: in that case the attributes must be enough
        to identify the operation of the subgraph. (This resembles an func.func
        without a body: there may be a body in a different module or the
        compiler may know how to implement it when it is an intrinsic.)

        Example:
        ```mlir
        func.func @subgraph(%arg0:  tensor<2xi64>) ->  tensor<2xi64> {
            %sum = xten_nn.subgraph (%c0 = %arg0 :  tensor<2xi64>) {
                // Implementation...
                xten_nn.output %out :  tensor<120xi64>
            } -> tensor<120xi64>
        return %sum :  tensor<120xi64>
        }
        ```
    }];

    let arguments = (ins Variadic<AnyType>:$captures);
    let results = (outs Variadic<AnyType>:$results);
    let regions = (region MaxSizedRegion<1>:$content);

    let hasCustomAssemblyFormat = 1;
    let hasVerifier = 1;

}

//===----------------------------------------------------------------------===//
// OutputOp
//===----------------------------------------------------------------------===//

def XTenNN_OutputOp : XTenNN_Op<"output", [
            HasParent<"SubgraphOp">,
            Pure,
            Terminator,
            ReturnLike]> {
    let summary = "Defines the output value of a subgraph or node";
    let description = [{
        The `xten_nn.output` operation serves as the terminator for XTenNN operations
        that declare a region that produces result values.

        Example:
        ```mlir
        %sum = xten_nn.subgraph (%c0 = %arg0 :  tensor<2xi64>) {
            // Implementation...
            xten_nn.output %result : tensor<120xi64>
        }
        ```
    }];

    let arguments = (ins Variadic<AnyType>:$operands);

    let assemblyFormat = [{ attr-dict ($operands^ `:` type($operands))?}];
}

def XTenNN_UnspecifiedOp : XTenNN_Op<"unspecified", [ConstantLike, Pure]> {
  let summary = "Materializes an unspecified value";
  let description = [{
    The `xten_nn.unspecified` op materializes a constant-like unspecified value.

    For integer result types, the value may be any integer value.
    For floating-point result types, the value may be any finite, non-NaN,
    non-infinite value.

    ```mlir
    %0 = xten_nn.unspecified : tensor<f32>
    ```
  }];

  let results = (outs AnyType:$result);

  let assemblyFormat = "attr-dict `:` type($result)";

  let hasFolder = 1;
}


def XTenNN_QuantizeOp: XTenNN_Op<"quantize", [
            Elementwise,
            Pure,
            SameOperandsAndResultShape]> {
  let summary = "Quantizes a float tensor to a signless or unsigned integer tensor of given width.";
  let description = [{
    Quantizes a given float tensor into a signless or unsigned integer tensor of given width.
    Since tosa is using signless/unsigned types currently, we also consider signless integer types for
    signed ones when the type is not unsigned until tosa support signed integers.

    Applies the following linear quantization to the input tensor x:
      y = round((x / scale) + zero_point)

    Iff log2(scale) is representable as si32 and zero_point == 0, shift is set to log2(scale).
    In this case the quantization is equal to:
      y = round( x / 2^shift )

    Round will saturate to the range of the output type and the rounding mode is set to half
    to nearest even.
  }];

  let arguments = (ins
    XTenNN_AnyFloatTensor:$input,
    OptionalAttr<SI32Attr>:$shift,
    F32Attr:$scale, // Restricted to F32 for now, but may be relaxed in the future
    XTenNN_AnyIntegerAttr:$zero_point
  );

  let results = (outs XTenNN_AnySignlessOrUnsignedIntegerTensor:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Type":$output, "::mlir::Value":$input, "::mlir::FloatAttr":$scale, "::mlir::IntegerAttr":$zeroPoint)>,
    OpBuilder<(ins "::mlir::Type":$output, "::mlir::Value":$input, "int32_t":$shift)>
  ];


  //  `(`$input `:` type($input)`)` attr-dict `->` type($output);
  // Zero point is optional if scale is set, defaults to 0
  // If shift is set but not scale, scale is based on the shift. Setting a zero point is not allowed in this case
  let hasCustomAssemblyFormat = 1;
  let hasFolder = 1;
  let hasVerifier = 1;
}

def XTenNN_DequantizeOp: XTenNN_Op<"dequantize", [
            Elementwise,
            Pure,
            SameOperandsAndResultShape]> {
  let summary = "Dequantizes a signless/unsigned integer tensor of given bitwidth to a float tensor.";
  let description = [{
    Dequantizes a signless/unsigned integer tensor of given bitwidth to a float tensor.
    Since tosa is using signless/unsigned types currently, we also consider signless integer types for
    signed ones when the type is not unsigned until tosa support signed integers.

    Applies the following linear dequantization to the input tensor x:
      y = (x - zero_point) * scale

    Iff log2(scale) is representable as si32 and zero_point == 0, shift is set to log2(scale).
    In this case the dequantization is equal to:
      y = x  * ( 2^shift )
  }];

  let arguments = (ins
    XTenNN_AnySignlessOrUnsignedIntegerTensor:$input,
    OptionalAttr<SI32Attr>:$shift,
    F32Attr:$scale, // Restricted to F32 for now, but may be relaxed in the future
    XTenNN_AnyIntegerAttr:$zero_point
  );

  let results = (outs XTenNN_AnyFloatTensor:$output);

  let builders = [
    OpBuilder<(ins "::mlir::Type":$output, "::mlir::Value":$input, "::mlir::FloatAttr":$scale, "::mlir::IntegerAttr":$zeroPoint)>,
    OpBuilder<(ins "::mlir::Type":$output, "::mlir::Value":$input, "int32_t":$shift)>
  ];

  //  `(`$input `:` type($input)`)` attr-dict `->` type($output);
  // Zero point is optional if scale is set, defaults to 0
  // If shift is set but not scale, scale is based on the shift. Setting a zero point is not allowed in this case
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def XTenNN_GroupQuantizeOp: XTenNN_Op<"group_quantize", [
            Pure]> {
  let summary = "Group quantizes a float32 tensor to an integer tensor of given width.";
  let description = [{
    Quantizes a given float32 tensor into a integer tensor of given width.

    Scales and zeros must have a shape that is broadcastable to the input shape.
    Input and scales most have the same dtype, as must zeros and quants.
    The range of values in zeros and quants is given by the min and max attributes,
    and the bits attribute gives the number of integer bits required for that range.

    Applies the following linear quantization:
      quants[a][b][c] = round( (input[a][b][c] / scales[a][b][c]) + zeros[a][b][c] )

    Round will saturate to the range of the output type and the rounding mode is set to half
    to nearest even.
  }];

  let arguments = (ins
    XTenNN_AnyFloatTensor:$input,
    XTenNN_AnyFloatTensor:$scales,
    XTenNN_AnySignlessOrUnsignedIntegerTensor:$zeros,
    SI32Attr:$min,
    SI32Attr:$max,
    SI32Attr:$bits
);

  let results = (outs XTenNN_AnySignlessOrUnsignedIntegerTensor:$quants);

  let assemblyFormat = [{ `(`$input `:` type($input) `,` $scales `:` type($scales) `,` $zeros `:` type($zeros)`)` attr-dict `->` type($quants) }];

  let hasFolder = 1;
  let hasVerifier = 1;
}

def XTenNN_GroupDequantizeOp: XTenNN_Op<"group_dequantize", [
            Pure]> {
  let summary = "Group dequantizes an integer tensor of given width to a float32 tensor.";
  let description = [{
    Dequantizes an integer tensor of given width to a float32 tensor.

    Scales and zeros must have a shape that is broadcastable to the quants shape.
    Output and scales most have the same dtype, as must zeros and quants.
    The range of values in zeros and quants is given by the min and max attributes,
    and the bits attribute gives the number of integer bits required for that range.

    Applies the following linear dequantization to the input tensor x:
      output[a][b][c] = (quants[a][b][c] - zeros[a][b][c]) * scales[a][b][c]
  }];

  let arguments = (ins
    XTenNN_AnySignlessOrUnsignedIntegerTensor:$quants,
    XTenNN_AnyFloatTensor:$scales,
    XTenNN_AnySignlessOrUnsignedIntegerTensor:$zeros,
    SI32Attr:$min,
    SI32Attr:$max,
    SI32Attr:$bits
  );

  let results = (outs XTenNN_AnyFloatTensor:$output);

  let assemblyFormat = [{ `(`$quants `:` type($quants) `,` $scales `:` type($scales)`,` $zeros `:` type($zeros)`)` attr-dict `->` type($output) }];

  let hasVerifier = 1;
}

def XTenNN_LoadExternalConstOp: XTenNN_Op<"load_external_const", [
            Pure]> {
  let summary = "Loads a constant from an external source as a const operator.";
  let description = [{
    Represents a constant value that can be provided by a `method`, but the values are not otherwise available.
    The `method` is compiler-known and implemented, and not defined by this operation.
    The default conceptual `method` is "h5", indicating that the value is stored in an h5 `file` at index `key`.

    Unfortunately, this operation cannot carry the ConstantLike trait as a Fold operation
    is required to be implemented for constants. For this particular operation we cannot return
    a sensible value as other dialect constants do since the value is stored within a file.

    This implementation follows closely to what `ml_program.global_load_const` implements. As it too
    does not implement the ConstantLike trait.
  }];
  let arguments = (ins
    StrAttr:$key,
    StrAttr:$file,
    OptionalAttr<StrAttr>:$method
  );

  let results = (outs AnyTensor:$output);

  let builders = [
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes, "::llvm::StringRef":$key,
                   "::llvm::StringRef":$file)>
  ];

  let assemblyFormat = [{ attr-dict `->` type($output) }];
}

def XTenNN_KernelOp : XTenNN_Op<"kernel", []> {
    let summary = "An opaque kernel";
    let description = [{
        The `xten_nn.kernel` operation defines an opaque computation with a name.
        Example:
        ```
          %c = xten_nn.kernel "myKernel" (%arg0 : tensor<2xi64>) {attr = 4 : i32} -> tensor<2xi64>
          %d:2 = xten_nn.kernel "frob" (%arg0 : tensor<2xi64>, %arg1 : tensor<4xi64>) -> tensor<2xi64>, tensor<1xi64>
          %e = xten_nn.kernel "matmul" (%arg0 : tensor<2xi64>) instantiation_args {N = 42 : i32} {attr = 4 : i32} -> tensor<2xi64>
        ```
    }];

    let arguments = (ins
      Variadic<AnyType>:$arguments,
      StrAttr:$name,
      OptionalAttr<ArrayAttr>:$instantiation_args,
      OptionalAttr<ArrayAttr>:$instantiation_arg_names
    );
    let results = (outs Variadic<AnyType>:$results);

    let builders = [
      OpBuilder<(ins
        "::mlir::TypeRange":$results,
        "::mlir::ValueRange":$arguments,
        "::llvm::StringRef":$name), [{
          build($_builder, $_state, results, arguments, name,
            ::mlir::ArrayAttr(), ::mlir::ArrayAttr());
        }]
      >
    ];

    let hasCustomAssemblyFormat = 1;
    let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Ops that are missing from the TOSA standard
//===----------------------------------------------------------------------===//

def TosaExtension : NativeOpTrait<"TosaExtension">;

class ArrayAttr<int n> : ConfinedAttr<ArrayAttr, [ArrayCount<n>]>;
class I64DenseArrayAttr<int n> : ConfinedAttr<DenseI64ArrayAttr, [DenseArrayCount<n>]>;

def XtenNN_GridSampleOp: XTenNN_Op<"grid_sample", [Pure]> {
  let summary = "Performs gridsampling given an input and a flow-field grid.";
  let description = [{
    This operation is equivalent to `onnx.GridSample`, and computes the output value through
    the interpolation of the flow-field grid and the input.
  }];
  let arguments = (ins
    AnyTensor:$X,
    AnyTensor:$grid,
    I64Attr:$align_corners,
    I64Attr:$mode,
    I64Attr:$padding_mode
  );

  let results = (outs
    AnyTensor:$output
  );

  let assemblyFormat = [{ operands attr-dict `:` functional-type(operands, results) }];

  let hasVerifier = 1;
}

def XtenNN_ConvTransposeOp: XTenNN_Op<"ConvTranspose",[Pure, TosaExtension]> {
  let summary = "Perform ConvTranspose operation";
  let description = [{
    This operation is equivalent to `onnx.ConvTranspose` and computes the ConvTranspose.
  }];

  let arguments = (ins
    4DTensorOf<[AnyFloat]>:$input,
    4DTensorOf<[AnyFloat]>:$weights,
    1DTensorOf<[AnyFloat]>:$bias,
    ArrayAttr<2>:$pad,
    I64DenseArrayAttr<2>:$output_padding,
    I64DenseArrayAttr<2>:$stride,
    I64DenseArrayAttr<2>:$dilation,
    I64Attr:$group
  );

  let results = (outs
    4DTensorOf<[AnyFloat]>:$output
  );

  let assemblyFormat = [{ operands attr-dict `:` functional-type(operands, results) }];
}

#endif // XTENNN_OPS
