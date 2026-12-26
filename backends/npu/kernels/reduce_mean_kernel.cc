// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "kernels/funcs/npu_funcs.h"
#include "kernels/funcs/npu_op_runner.h"

namespace custom_kernel {

template <typename T, typename Context>
void MeanRawKernel(const Context& dev_ctx,
                   const phi::DenseTensor& x,
                   const phi::IntArray& axes,
                   bool keep_dim,
                   bool reduce_all,
                   phi::DenseTensor* out) {
  auto dims = axes.GetData();
  dev_ctx.template Alloc<T>(out);
  if (x.dims().size() == 0) {
    TensorCopy(dev_ctx, x, true, out);
    return;
  }
  aclrtStream stream = static_cast<aclrtStream>(dev_ctx.stream());

  auto input_dims = x.dims();
  if (reduce_all || dims.size() == 0) {
    dims.clear();
    for (int i = 0; i < input_dims.size(); i++) {
      dims.push_back(static_cast<int>(i));
    }
  }
  NpuOpRunner runner;
  runner.SetType("ReduceMean")
      .AddInput(x)
      .AddInput(dev_ctx, std::move(dims))
      .AddOutput(*out)
      .AddAttrs({{"keep_dims", keep_dim}})
      .Run(stream);
}

template <typename T, typename Context>
void MeanKernel(const Context& dev_ctx,
                const phi::DenseTensor& x,
                const phi::IntArray& dims,
                bool keep_dim,
                phi::DenseTensor* out) {
  DO_COMPATIBILITY(aclnnMean,
                   (custom_kernel::MeanRawKernel<T>(
                       dev_ctx, x, dims, keep_dim, false, out)));
  dev_ctx.template Alloc<T>(out);
  auto dst_dtype = ConvertToNpuDtype(x.dtype());
  EXEC_NPU_CMD(aclnnMean, dev_ctx, x, dims, keep_dim, dst_dtype, *out);
}

// Keep the reciprocal in FP32 on the legacy path. Scaling the smaller
// gradient avoids a full-sized FP32 buffer.
template <typename T, typename Context>
void MeanGradAclop(const Context& dev_ctx,
                   const phi::DenseTensor& grad,
                   int64_t count,
                   phi::DenseTensor* scaled,
                   phi::DenseTensor* x_grad) {
  auto muls = [](const std::vector<phi::DenseTensor>& inputs,
                 const std::vector<phi::DenseTensor>& outputs,
                 const NPUAttributeMap& attrs,
                 const phi::CustomContext& ctx) {
    NpuOpRunner("Muls", inputs, outputs, attrs).Run(ctx.stream());
  };
  NpuOpRunner::TypeAdapter({grad},
                           {*scaled},
                           {{"value", 1.0f / static_cast<float>(count)}},
                           dev_ctx,
                           muls,
                           {phi::DataType::FLOAT32},
                           {phi::DataType::FLOAT32});

  NpuBroadcast<T>(dev_ctx, scaled, 0, x_grad->dims(), x_grad);
}

template <typename T, typename Context>
void MeanGradKernel(const Context& dev_ctx,
                    const phi::DenseTensor& x,
                    const phi::DenseTensor& out_grad,
                    const phi::IntArray& axes,
                    bool /*keep_dim*/,
                    bool reduce_all,
                    phi::DenseTensor* x_grad) {
  if (x.numel() == 0) {
    dev_ctx.template Alloc<T>(x_grad);
    return;
  }
  auto grad = out_grad;
  const int64_t count = x.numel() / out_grad.numel();
  // Scalar inputs and singleton reductions need no scaling or broadcasting.
  if (count == 1) {
    grad.Resize(x.dims());
    TensorCopy(dev_ctx, grad, false, x_grad);
    return;
  }

  auto dims = x.dims();
  auto reduce_dims = axes.GetData();
  if (reduce_all || reduce_dims.empty()) {
    for (int i = 0; i < dims.size(); ++i) {
      dims[i] = 1;
    }
  } else {
    for (auto d : reduce_dims) {
      dims[d < 0 ? d + dims.size() : d] = 1;
    }
  }

  grad.Resize(dims);

  // Scale the smaller tensor first. Neither count nor its reciprocal
  // has to be representable in the output dtype.
  phi::DenseTensor scaled;
  scaled.Resize(dims);
  dev_ctx.template Alloc<T>(&scaled);
  dev_ctx.template Alloc<T>(x_grad);
  DO_COMPATIBILITY(aclnnDivs,
                   (custom_kernel::MeanGradAclop<T, Context>(
                       dev_ctx, grad, count, &scaled, x_grad)));
  DO_COMPATIBILITY(aclnnInplaceCopy,
                   (custom_kernel::MeanGradAclop<T, Context>(
                       dev_ctx, grad, count, &scaled, x_grad)));
  phi::Scalar divisor(static_cast<float>(count));
  EXEC_NPU_CMD(aclnnDivs, dev_ctx, grad, divisor, scaled);
  EXEC_NPU_CMD(aclnnInplaceCopy, dev_ctx, *x_grad, scaled);
}

}  // namespace custom_kernel

PD_REGISTER_PLUGIN_KERNEL(mean_raw,
                          npu,
                          ALL_LAYOUT,
                          custom_kernel::MeanRawKernel,
                          float,
                          phi::dtype::float16,
                          phi::dtype::bfloat16) {}

PD_REGISTER_PLUGIN_KERNEL(mean,
                          npu,
                          ALL_LAYOUT,
                          custom_kernel::MeanKernel,
                          float,
                          phi::dtype::float16,
                          phi::dtype::bfloat16) {}

PD_REGISTER_PLUGIN_KERNEL(mean_grad,
                          npu,
                          ALL_LAYOUT,
                          custom_kernel::MeanGradKernel,
                          float,
                          phi::dtype::float16,
                          phi::dtype::bfloat16) {}
