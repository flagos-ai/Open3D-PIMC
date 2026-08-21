// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"
#include "l1_workspace.hpp"
#include "tensor.h"
#include "tx_runtime.h"

namespace py = pybind11;
using runtime::rcs2::Engine;

// Helper: convert txError_t to a human-readable string for Python exception messages.
static std::string tx_error_message(txError_t err) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "txError_t = 0x%08x (%d)", static_cast<unsigned>(err), static_cast<int>(err));
    return buf;
}

PYBIND11_MODULE(txruntime, m) {
    m.doc() = "pybind11 wrapper for the rcs2 tx runtime and Engine.";

    // -------- Custom exception: TxError -----------------------------------------
    // pybind11's exception wrapper is not a C++ throwable itself; we use
    // std::runtime_error as the C++ carrier and a translator that maps it to
    // the custom TxError Python class.
    static py::exception<std::runtime_error> TxError(m, "TxError", PyExc_RuntimeError);
    TxError.doc() = "Raised when a tx_runtime or Engine call returns a non-zero txError_t.";
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const std::runtime_error &e) {
            TxError(e.what());
        }
    });

    // Convenience: throws std::runtime_error (translated to TxError) if expr is
    // not TX_SUCCESS. Macros so we can forward arbitrary expressions.
#define CHECK_RC(expr)                                        \
    do {                                                      \
        txError_t _err = (expr);                              \
        if (_err != TX_SUCCESS) {                             \
            throw std::runtime_error(tx_error_message(_err)); \
        }                                                     \
    } while (0)

    // -------- txError_t: expose key codes as module-level ints -----------------
    m.attr("TX_SUCCESS") = static_cast<int>(TX_SUCCESS);

    // -------- txDataType_t enum (torch-style attribute names) ----------------
    py::enum_<txDataType_t>(m, "Dtype", "Tensor element data type (names follow torch).")
        .value("float16", txDataType_t::Fmt_FP16)
        .value("bfloat16", txDataType_t::Fmt_BF16)
        .value("float32", txDataType_t::Fmt_FP32)
        .value("tf32", txDataType_t::Fmt_TF32)
        .value("float8_e4m3", txDataType_t::Fmt_FP8_E4M3)
        .value("float4", txDataType_t::Fmt_FP4)
        .value("bool", txDataType_t::Fmt_BOOL)
        .value("int8", txDataType_t::Fmt_INT8)
        .value("int16", txDataType_t::Fmt_INT16)
        .value("int32", txDataType_t::Fmt_INT32)
        .value("int64", txDataType_t::Fmt_INT64)
        .value("uint8", txDataType_t::Fmt_UINT8)
        .value("uint16", txDataType_t::Fmt_UINT16)
        .value("uint32", txDataType_t::Fmt_UINT32)
        .value("uint64", txDataType_t::Fmt_UINT64)
        .value("unused", txDataType_t::Fmt_UNUSED)
        .export_values();

    // -------- txTensor_t struct binding ---------------------------------------
    py::class_<txTensor_t>(m, "Tensor", "Tensor descriptor passed to Engine.launch.")
        // Default ctor: zero-initialized struct; set fields afterwards.
        .def(py::init<>())
        // Convenience ctor mirroring the Pythonic call style:
        //   Tensor(addr=dev_ptr, shape=[2, 4], dtype=DType.float16)
        // `dim` is derived as len(shape); pass it as a positional or skip
        // the field. Args are also positional in the order (addr, shape, dtype).
        .def(py::init([](uint64_t addr, const std::vector<uint64_t> &shape, txDataType_t dtype) {
                 txTensor_t t{};
                 t.dim = shape.size();
                 t.dtype = dtype;
                 t.addr = addr;
                 for (size_t i = 0; i < MAX_SHAPE_DIM; ++i) {
                     t.shape[i] = (i < shape.size()) ? shape[i] : 0;
                 }
                 return t;
             }),
             py::arg("addr"), py::arg("shape"), py::arg("dtype"),
             "Construct a Tensor. `dim` is derived from len(shape); `shape` is padded with 0 to MAX_SHAPE_DIM.")
        .def_readwrite("dim", &txTensor_t::dim, "Number of valid shape dimensions.")
        .def_property(
            "shape", [](const txTensor_t &t) { return std::vector<uint64_t>(t.shape, t.shape + MAX_SHAPE_DIM); },
            [](txTensor_t &t, const std::vector<uint64_t> &v) {
                for (size_t i = 0; i < MAX_SHAPE_DIM; ++i) {
                    t.shape[i] = (i < v.size()) ? v[i] : 0;
                }
            },
            "Shape as a list of up to 6 uint64 values; shorter lists are right-padded with 0.")
        .def_readwrite("dtype", &txTensor_t::dtype, "Element data type (see DType).")
        .def_readwrite("addr", &txTensor_t::addr, "Device pointer as a uint64.");

    // -------- txMemcpyKind: expose the modes as module-level ints -----------
    // The cmodel tx_runtime.h ships only 4 directions (no txMemcpyDefault).
    m.attr("memcpy_host_to_host") = static_cast<int>(txMemcpyHostToHost);
    m.attr("memcpy_host_to_device") = static_cast<int>(txMemcpyHostToDevice);
    m.attr("memcpy_device_to_host") = static_cast<int>(txMemcpyDeviceToHost);
    m.attr("memcpy_device_to_device") = static_cast<int>(txMemcpyDeviceToDevice);

    // -------- txStream_t / txModule_t / device pointers as raw uintptr_t ------
    // We intentionally do not wrap these in a Python class: lifetime is managed
    // explicitly by the caller via stream_destroy / module_unload / free,
    // matching the C++ Engine's contract.

    // stream_create() -> int (uintptr_t)
    m.def(
        "stream_create",
        []() -> uintptr_t {
            txStream_t s = nullptr;
            CHECK_RC(txStreamCreate(&s));
            return reinterpret_cast<uintptr_t>(s);
        },
        "Create a new asynchronous stream. Returns the stream handle as an int.");

    // stream_destroy(stream: int) -> None
    m.def(
        "stream_destroy", [](uintptr_t stream) { CHECK_RC(txStreamDestroy(reinterpret_cast<txStream_t>(stream))); },
        py::arg("stream"), "Destroy a stream previously created by stream_create.");

    // stream_synchronize(stream: int) -> None
    m.def(
        "stream_synchronize",
        [](uintptr_t stream) { CHECK_RC(txStreamSynchronize(reinterpret_cast<txStream_t>(stream))); },
        py::arg("stream"), "Block until all operations on the stream have completed.");

    // module_load(path: str) -> int (uintptr_t)
    // Reads the ELF file on the C++ side, then calls txModuleLoad.
    m.def(
        "module_load",
        [](const std::string &path) -> uintptr_t {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f) {
                throw std::runtime_error("module_load: cannot open file: " + path);
            }
            std::streamsize size = f.tellg();
            if (size < 0) {
                throw std::runtime_error("module_load: tellg() failed for: " + path);
            }
            f.seekg(0, std::ios::beg);
            std::string buf(static_cast<size_t>(size), '\0');
            if (size > 0 && !f.read(buf.data(), size)) {
                throw std::runtime_error("module_load: failed to read: " + path);
            }
            txModule_t mod = nullptr;
            // The C signature takes (const char*, uint32_t); std::string::data() is non-null
            // when the string is non-empty and the buffer is valid through the call.
            CHECK_RC(txModuleLoad(&mod, buf.data(), static_cast<uint32_t>(buf.size())));
            return reinterpret_cast<uintptr_t>(mod);
        },
        py::arg("path"), "Load a kernel module from a file path. Returns the module handle.");

    // module_unload(module: int) -> None
    m.def(
        "module_unload", [](uintptr_t mod) { CHECK_RC(txModuleUnload(reinterpret_cast<txModule_t>(mod))); },
        py::arg("module"), "Unload a module previously returned by module_load.");

    // malloc(size: int) -> int (uintptr_t)
    m.def(
        "malloc",
        [](uint64_t size) -> uintptr_t {
            void *ptr = nullptr;
            CHECK_RC(txMalloc(&ptr, size));
            return reinterpret_cast<uintptr_t>(ptr);
        },
        py::arg("size"), "Allocate device memory of `size` bytes. Returns the device pointer as an int.");

    // free(ptr: int) -> None
    m.def(
        "free", [](uintptr_t ptr) { CHECK_RC(txFree(reinterpret_cast<void *>(ptr))); }, py::arg("ptr"),
        "Free device memory previously allocated by malloc.");

    // memcpy(dst, src, size, kind) -> None
    //   dst  : int | bytes | bytearray | memoryview
    //   src  : int | bytes | bytearray | memoryview
    //   size : int
    //   kind : int (one of the memcpy_* constants)
    // txMemcpy(dst, src) is symmetric in pointer type — only the kind decides
    // which direction the data flows. Both args may be an int (device pointer)
    // or a bytes-like host buffer.
    m.def(
        "memcpy",
        [](py::object dst, py::object src, uint64_t size, int kind) {
            std::string dst_owned;
            std::string src_owned;

            auto resolve = [&](py::object arg, std::string &owned) -> void * {
                if (py::isinstance<py::int_>(arg)) {
                    return reinterpret_cast<void *>(arg.cast<uintptr_t>());
                }
                if (py::isinstance<py::bytes>(arg)) {
                    owned = arg.cast<py::bytes>();
                    if (owned.size() < size) {
                        throw py::value_error("memcpy: bytes arg shorter than `size`.");
                    }
                    return const_cast<char *>(owned.data());
                }
                if (py::isinstance<py::bytearray>(arg)) {
                    py::bytearray ba = arg.cast<py::bytearray>();
                    if (static_cast<uint64_t>(ba.size()) < size) {
                        throw py::value_error("memcpy: bytearray arg shorter than `size`.");
                    }
                    return PyByteArray_AsString(ba.ptr());
                }
                throw py::type_error(
                    "memcpy: arg must be an int (device pointer) or bytes/bytearray "
                    "(host buffer).");
            };

            void *dst_ptr = resolve(dst, dst_owned);
            void *src_ptr = resolve(src, src_owned);
            CHECK_RC(txMemcpy(dst_ptr, src_ptr, size, static_cast<txMemcpyKind>(kind)));
        },
        py::arg("dst"), py::arg("src"), py::arg("size"), py::arg("kind"),
        "Copy `size` bytes between host and device. Both `dst` and `src` may be an int\n"
        "(device pointer) or a bytes/bytearray (host buffer); `kind` selects the direction.");

    // set_device(dev: int) -> None
    m.def(
        "set_device", [](uint32_t dev) { CHECK_RC(txSetDevice(dev)); }, py::arg("dev"), "Set the active device.");

    // get_device() -> int
    m.def(
        "get_device",
        []() -> int {
            uint32_t dev = 0;
            CHECK_RC(txGetDevice(&dev));
            return static_cast<int>(dev);
        },
        "Return the active device id.");

    // -------- L1Workspace -----------------------------------------------------
    py::class_<runtime::rcs2::L1Workspace>(m, "L1Workspace",
                                           "L1 scratch memory pool. Shared across engines on the same stream.")
        .def(py::init<>())
        .def(py::init<uint64_t>(), py::arg("initial_size"),
             "Create a workspace with `initial_size` bytes pre-allocated.")
        .def("reserve", &runtime::rcs2::L1Workspace::reserve, py::arg("required_size"),
             "Ensure at least `required_size` bytes. Old memory is retained until sync().")
        .def("sync", &runtime::rcs2::L1Workspace::sync, py::arg("stream"),
             "Synchronize the stream and free all retired allocations.");

    // -------- Engine ----------------------------------------------------------
    py::class_<Engine>(m, "Engine",
                       "Compiled-model launcher. Use Engine(model_path) and pass a stream returned by\n"
                       "stream_create() to launch / launch_async / sync.")
        // ctor #1: model_path only — Engine creates its own internal stream (kept
        // consistent with the C++ Engine contract; the internal stream is unused
        // and is not destroyed, matching the C++ behavior).
        .def(py::init<const std::string &>(), py::arg("model_path"),
             "Construct an Engine. `model_path` is a directory containing model_info.json.")
        .def(
            "launch",
            [](Engine &self, std::vector<txTensor_t> inputs, std::vector<txTensor_t> outputs, uintptr_t stream) {
                CHECK_RC(self.launch(inputs, outputs, reinterpret_cast<txStream_t>(stream)));
            },
            py::arg("inputs"), py::arg("outputs"), py::arg("stream"),
            "Synchronously launch the kernel: dispatches via the stream and blocks until done.\n"
            "Raises TxError on non-zero return.")
        .def(
            "launch_async",
            [](Engine &self, std::vector<txTensor_t> inputs, std::vector<txTensor_t> outputs, uintptr_t stream) {
                CHECK_RC(self.launchAsync(inputs, outputs, reinterpret_cast<txStream_t>(stream)));
            },
            py::arg("inputs"), py::arg("outputs"), py::arg("stream"),
            "Asynchronously launch the kernel. The caller must sync via stream_synchronize\n"
            "or engine.sync. Raises TxError on non-zero return.")
        .def(
            "sync", [](Engine &self, uintptr_t stream) { CHECK_RC(self.sync(reinterpret_cast<txStream_t>(stream))); },
            py::arg("stream"), "Block until all operations on the stream have completed. Raises TxError on non-zero.")
        .def_property_readonly("l1_imm_size", &Engine::l1ImmSize,
                               "Required L1 immediate size (bytes) for this kernel. Read from model_info.json.")
        .def("set_workspace", &Engine::setWorkspace, py::arg("workspace"),
             "Set a shared L1Workspace. Multiple engines on the same stream can share one workspace.")
        .def_property_readonly("emulated", &Engine::emulated, "running in emulated environment or not");

#undef CHECK_RC
}
