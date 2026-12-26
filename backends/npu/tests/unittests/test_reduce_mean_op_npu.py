# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import print_function

import unittest

import numpy as np
import paddle
from tests.op_test import OpTest, convert_float_to_uint16, convert_uint16_to_float
from npu_utils import check_soc_version, check_run_big_shape_test

paddle.enable_static()


class TestMeanOp(OpTest):
    def set_npu(self):
        self.__class__.use_custom_device = True

    def setUp(self):
        self.set_npu()
        self.init_data()
        self.op_type = "reduce_mean"
        self.inputs = {"X": self.x}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}

    def init_data(self):
        self.x = np.random.random((5, 6, 10)).astype("float32")

    def test_check_output(self):
        self.check_output_with_place(paddle.CustomPlace("npu", 0))

    def test_check_grad(self):
        self.check_grad_with_place(paddle.CustomPlace("npu", 0), ["X"], "Out")


@check_run_big_shape_test()
class TestMeanOpRank1(TestMeanOp):
    def init_data(self):
        self.x = np.random.random((2, 4096, 1)).astype("float32")


class TestMeanOpFP16(OpTest):
    def set_npu(self):
        self.__class__.use_custom_device = True

    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random((5, 6, 10)).astype("float16")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}

    def test_check_output(self):
        self.check_output_with_place(paddle.CustomPlace("npu", 0))

    def test_check_grad(self):
        self.check_grad_with_place(paddle.CustomPlace("npu", 0), ["X"], "Out")


class TestMeanOpBF16(OpTest):
    def set_npu(self):
        self.__class__.use_custom_device = True

    def setUp(self):
        self.set_npu()
        self.init_dtype()
        self.init_data()
        self.op_type = "reduce_mean"
        self.inputs = {"X": self.x}
        self.outputs = {"Out": self.out}

    def init_dtype(self):
        self.dtype = np.uint16

    def init_data(self):
        self.x = convert_float_to_uint16(np.random.random((5, 6, 10)).astype("float32"))
        self.out = convert_uint16_to_float(self.x).mean(axis=0)

    @check_soc_version
    def test_check_output(self):
        self.check_output_with_place(paddle.CustomPlace("npu", 0), atol=0.004)

    @check_soc_version
    def test_check_grad(self):
        self.check_grad_with_place(paddle.CustomPlace("npu", 0), ["X"], "Out")


class TestMeanOp5DBF16(TestMeanOpBF16):
    def init_data(self):
        self.x = convert_float_to_uint16(
            np.random.random((1, 2, 5, 6, 10)).astype("float32")
        )
        self.out = convert_uint16_to_float(self.x).mean(axis=0)


class TestReduceAllBF16(TestMeanOpBF16):
    def init_data(self):
        self.x = convert_float_to_uint16(
            np.random.random((5, 6, 2, 10)).astype("float32")
        )
        self.attrs = {"reduce_all": True}
        self.out = convert_uint16_to_float(self.x).mean()


class Test1DReduceBF16(TestMeanOpBF16):
    def init_data(self):
        self.x = convert_float_to_uint16(np.random.random((120)).astype("float32"))
        self.out = convert_uint16_to_float(self.x).mean(axis=0)


class TestMeanOp6DBF16(TestMeanOpBF16):
    def init_data(self):
        self.x = convert_float_to_uint16(
            np.random.random((1, 1, 2, 5, 6, 10)).astype("float32")
        )
        self.out = convert_uint16_to_float(self.x).mean(axis=0)


class TestMeanOpNumel1(OpTest):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random((1, 1, 1)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}


class TestMeanOp5D(TestMeanOp):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random((1, 2, 5, 6, 10)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}


class TestMeanOp6D(TestMeanOp):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random((1, 1, 2, 5, 6, 10)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}


class TestMeanOp8D(TestMeanOp):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {
            "X": np.random.random((1, 3, 1, 2, 1, 4, 3, 10)).astype("float32")
        }
        self.attrs = {"dim": (0, 3)}
        self.outputs = {"Out": self.inputs["X"].mean(axis=(0, 3))}


class Test1DReduce(TestMeanOp):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random(120).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}


class Test2DReduce0(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.attrs = {"dim": [0]}
        self.inputs = {"X": np.random.random((20, 10)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=0)}


class Test2DReduce1(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.attrs = {"dim": [1]}
        self.inputs = {"X": np.random.random((20, 10)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=tuple(self.attrs["dim"]))}


class Test3DReduce0(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.attrs = {"dim": [1]}
        self.inputs = {"X": np.random.random((5, 6, 7)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=tuple(self.attrs["dim"]))}


class Test3DReduce1(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.attrs = {"dim": [2]}
        self.inputs = {"X": np.random.random((5, 6, 7)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=tuple(self.attrs["dim"]))}


class Test3DReduce2(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.attrs = {"dim": [-2]}
        self.inputs = {"X": np.random.random((5, 6, 7)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=tuple(self.attrs["dim"]))}


class Test3DReduce3(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.attrs = {"dim": [1, 2]}
        self.inputs = {"X": np.random.random((5, 6, 7)).astype("float32")}
        self.outputs = {"Out": self.inputs["X"].mean(axis=tuple(self.attrs["dim"]))}


class TestKeepDimReduce(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random((5, 6, 10)).astype("float32")}
        self.attrs = {"dim": [1], "keep_dim": True}
        self.outputs = {
            "Out": self.inputs["X"].mean(
                axis=tuple(self.attrs["dim"]), keepdims=self.attrs["keep_dim"]
            )
        }


class TestKeepDim8DReduce(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {
            "X": np.random.random((2, 5, 3, 2, 2, 3, 4, 2)).astype("float32")
        }
        self.attrs = {"dim": (3, 4, 5), "keep_dim": True}
        self.outputs = {
            "Out": self.inputs["X"].mean(
                axis=tuple(self.attrs["dim"]), keepdims=self.attrs["keep_dim"]
            )
        }


class TestReduceAll(Test1DReduce):
    def setUp(self):
        self.set_npu()
        self.op_type = "reduce_mean"
        self.inputs = {"X": np.random.random((5, 6, 2, 10)).astype("float32")}
        self.attrs = {"reduce_all": True}
        self.outputs = {"Out": self.inputs["X"].mean()}


class TestMeanGradLargeReduction(unittest.TestCase):
    def test_fp16(self):
        # The reduction size overflows FP16, but both gradients are representable.
        with paddle.base.dygraph.guard(paddle.CustomPlace("npu", 0)):
            x = paddle.zeros([256, 2, 256], dtype="float16")
            x.stop_gradient = False
            y = paddle.mean(x, axis=[0, -1])
            grad = paddle.to_tensor([1024.0, -512.0], dtype="float16")
            (dx,) = paddle.grad([y], [x], grad_outputs=[grad])

            self.assertEqual(dx.dtype, paddle.float16)
            expected = np.array([1.0 / 64, -1.0 / 128], dtype=np.float16)
            expected = np.broadcast_to(expected[None, :, None], x.shape)
            np.testing.assert_array_equal(dx.numpy(), expected)

    def test_fp16_reciprocal_underflow(self):
        # 1 / 2**25 rounds to zero in FP16. The scaled gradient does not.
        with paddle.base.dygraph.guard(paddle.CustomPlace("npu", 0)):
            x = paddle.zeros([1, 1 << 25], dtype="float16")
            x.stop_gradient = False
            y = paddle.mean(x, axis=1)
            grad = paddle.to_tensor([1024.0], dtype="float16")
            (dx,) = paddle.grad([y], [x], grad_outputs=[grad])

            self.assertEqual(dx.dtype, paddle.float16)
            self.assertEqual(dx.min().item(), 1.0 / 32768)
            self.assertEqual(dx.max().item(), 1.0 / 32768)

    def test_fp16_eight_dimensions(self):
        # Alternating reduction axes must still broadcast to all eight dimensions.
        with paddle.base.dygraph.guard(paddle.CustomPlace("npu", 0)):
            x = paddle.zeros([2, 4, 2, 8, 2, 16, 2, 128], dtype="float16")
            x.stop_gradient = False
            y = paddle.mean(x, axis=[1, 3, 5, 7], keepdim=True)
            grad = paddle.to_tensor(
                np.arange(16, dtype=np.float16).reshape(y.shape) * 64
            )
            (dx,) = paddle.grad([y], [x], grad_outputs=[grad])

            self.assertEqual(dx.dtype, paddle.float16)
            expected = grad.numpy().astype(np.float32) / 65536
            np.testing.assert_array_equal(
                dx.numpy(), np.broadcast_to(expected, x.shape)
            )


if __name__ == "__main__":
    unittest.main()
