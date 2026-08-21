# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
from .raisa_logger import get_logger
from raisa_inductor.runtime import txruntime
import os

logger = get_logger(__name__)


class _ArtifactOutput:
    """Minimal output spec for a compiled artifact without an FX graph.

    Stands in for a ``FakeTensor`` inside ``GraphExecutor.fake_outputs`` so
    the executor can be rebuilt from saved output metadata (shape/dtype)
    instead of a full FX graph.  Used by ``GraphExecutor.from_artifact``
    from the generated ``_test.py``.
    """

    __slots__ = ("_shape", "_dtype", "_device")

    def __init__(self, shape, dtype):
        self._shape = torch.Size(shape)
        self._dtype = dtype
        self._device = torch.device("cpu")

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def device(self):
        return self._device

    def numel(self):
        return self._shape.numel()

    def element_size(self):
        return self._dtype.itemsize


class GraphExecutor(torch.fx.GraphModule):
    def __init__(
        self,
        model_path: str,
        module: torch.nn.Module | dict[str, any],
        graph: torch.fx.Graph,
        module_name: str = "GraphModule",
    ):
        super().__init__(module, graph, module_name)
        self.model = model_path
        self.module = module
        self.graph = graph
        self.module_name = module_name
        self.fake_outputs = []
        for node in self.graph.find_nodes(op="output"):
            for iter in node.args[0]:
                tensor = iter.meta.get("val")
                assert isinstance(tensor, torch._subclasses.fake_tensor.FakeTensor)
                self.fake_outputs.append(tensor)

        if self.fake_outputs[0].device.type == "raisa":
            # we need malloc output tensors once before runtime
            self.graph_outputs = []
            for t in self.fake_outputs:
                assert isinstance(t, torch._subclasses.fake_tensor.FakeTensor)
                self.graph_outputs.append(torch.empty(t.shape, device=t.device, dtype=t.dtype))

        # init engine
        self.engine = txruntime.Engine(model_path)
        logger.debug("create runtime engine success %s", model_path)

    @property
    def l1_imm_size(self):
        return self.engine.l1_imm_size

    @classmethod
    def from_artifact(
        cls,
        model_path: str,
        outputs_meta: list[dict],
        module_name: str = "GraphModule",
    ) -> "GraphExecutor":
        """Build an executor from a compiled artifact path + output metadata.

        The generated ``_test.py`` uses this to run a compiled subgraph on
        the raisa backend without reconstructing the original FX graph:
        output shapes/dtypes come from the saved ``outputs_meta`` instead of
        graph node metadata, and inference runs through the same
        ``_infer_from_cpu`` path as unit tests.
        """
        # NOTE: don't assign executor.graph/module here — ``GraphModule``
        # intercepts ``graph`` via ``__setattr__`` and requires a Graph
        # instance, and neither attribute is used by ``_infer_from_cpu``.
        executor = cls.__new__(cls)
        executor.model = model_path
        executor.module_name = module_name
        executor.fake_outputs = []
        for m in outputs_meta:
            shape = tuple(m["shape"])
            dtype = getattr(torch, m["dtype"].split(".")[-1])
            executor.fake_outputs.append(_ArtifactOutput(shape, dtype))
        executor.engine = txruntime.Engine(model_path)
        logger.debug("create runtime engine from artifact success %s", model_path)
        return executor

    def __del__(self):
        if hasattr(self, "graph_outputs"):
            logger.debug("release tensor memory...")
            del self.graph_outputs

    def __call__(self, *args, **kwargs):
        with_cpu = args[0].device.type == "cpu"
        if with_cpu:
            return self._infer_from_cpu(*args)

        return self.__infer_from_tx8(*args)

    def __dtype_convert(self, torch_dtype: torch.dtype) -> txruntime.Dtype:
        dtype_map = {
            torch.float32: txruntime.Dtype.float32,
            torch.float16: txruntime.Dtype.float16,
            torch.bfloat16: txruntime.Dtype.bfloat16,
            torch.int8: txruntime.Dtype.int8,
            torch.uint8: txruntime.Dtype.uint8,
            torch.int16: txruntime.Dtype.int16,
            torch.uint16: txruntime.Dtype.uint16,
            torch.int64: txruntime.Dtype.int64,
            torch.uint64: txruntime.Dtype.uint64,
            torch.bool: txruntime.Dtype.bool,
            torch.int32: txruntime.Dtype.int32,
            torch.uint32: txruntime.Dtype.uint32,
            torch.float8_e4m3fn: txruntime.Dtype.float8_e4m3,
            torch.float4_e2m1fn_x2: txruntime.Dtype.float4,
        }
        return dtype_map[torch_dtype]

    # tx8 infer with the inputs and outputs on cpu memory
    # this is only used for unit tests
    def _infer_from_cpu(self, *args):
        logger.debug("inference from cpu with model: %s", self.model)
        # this is used for unit test only, performance is not important
        # 1. create inputs and outputs txTensor and malloc memory
        inputs_tensor = []
        for t in args:
            assert isinstance(t, torch.Tensor)
            memory_size = t.numel() * t.element_size()
            dev_mem = txruntime.malloc(memory_size)
            txruntime.memcpy(
                dev_mem, t.data_ptr(), memory_size, txruntime.memcpy_host_to_device
            )
            inputs_tensor.append(
                txruntime.Tensor(
                    addr=dev_mem, shape=t.shape, dtype=self.__dtype_convert(t.dtype)
                )
            )

        outputs_cpu = []
        outputs_tensor = []
        for tensor in self.fake_outputs:
            assert isinstance(
                tensor, (torch._subclasses.fake_tensor.FakeTensor, _ArtifactOutput)
            )
            memory_size = tensor.numel() * tensor.element_size()
            dev_mem = txruntime.malloc(memory_size)
            outputs_tensor.append(
                txruntime.Tensor(
                    addr=dev_mem,
                    shape=tensor.shape,
                    dtype=self.__dtype_convert(tensor.dtype),
                )
            )
            # create the result tensors
            outputs_cpu.append(
                torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
            )

        # 2. create stream
        stream = txruntime.stream_create()

        # 3. kernel launch to start infererence
        self.engine.launch(inputs_tensor, outputs_tensor, stream)

        # 4. read output
        for dev, cpu in zip(outputs_tensor, outputs_cpu):
            txruntime.memcpy(
                cpu.data_ptr(),
                dev.addr,
                cpu.numel() * cpu.element_size(),
                txruntime.memcpy_device_to_host,
            )

        txruntime.stream_destroy(stream)
        for t in inputs_tensor:
            txruntime.free(t.addr)
        for t in outputs_tensor:
            txruntime.free(t.addr)
        return tuple(outputs_cpu)

    def __infer_from_tx8(self, *args):
        logger.debug("begin inference from raisa with model: %s, name: %s", self.model, self.module_name)
        # TODO: move import outside the function
        import torch_raisa
        assert args[0].device.type == "raisa"

        inputs_tensor = []
        for t in args:
            assert isinstance(t, torch.Tensor)
            inputs_tensor.append(
                txruntime.Tensor(
                    addr=t.data_ptr(), shape=t.shape, dtype=self.__dtype_convert(t.dtype)
                )
            )

        idx = 0
        outputs_tensor = []
        for tensor in self.fake_outputs:
            assert isinstance(tensor, torch._subclasses.fake_tensor.FakeTensor)
            outputs_tensor.append(
                txruntime.Tensor(
                    addr=self.graph_outputs[idx].data_ptr(),
                    shape=tensor.shape,
                    dtype=self.__dtype_convert(tensor.dtype),
                )
            )
            idx += 1

        # TODO: return 0 for current_stream
        stream = torch_raisa._C._raisa_getCurrentRawStream(torch_raisa.current_device())
        # skip infer while in emulated environment and env is setted
        skip_infer = os.getenv("INDUCTOR_SKIP_INFERENCE")
        if not skip_infer or not self.engine.emulated():
            # use async kernel launch
            self.engine.launch_async(inputs_tensor, outputs_tensor, stream)

        if skip_infer:
            # synchronize and then release retired memory while warmup
            self.engine.sync(stream)

        logger.debug("end inference from raisa with model: %s, name: %s", self.model, self.module_name)
        return tuple(self.graph_outputs)