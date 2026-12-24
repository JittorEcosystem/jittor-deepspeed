"""Adapt selected Torch-private facilities while keeping DeepSpeed's real Engine.

Pinned ZeRO utility methods are replaced only for verified Jittor CUDA paths.
Basic DeepCompile uses Jittor's Torch compile frontend. Additional FX passes,
elastic launch and the optional CPU shared-memory extension remain unavailable.
The upstream public collective path remains responsible for communication.
"""
import ast
import ctypes
from functools import wraps
import hashlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys
import threading

import jittor as jt
from jittor.compat.transaction import (
    TransactionConflict, active_transaction, owned_runtime_hook, runtime_hook,
)
from ._common import (
    UnsupportedAdapterVersion, replace, replace_bound_aliases, require_version,
)
from ._finite import (
    make_check_overflow_serial, make_has_inf_or_nan,
    make_zero_has_overflow_partitioned_grads_serial,
    make_zero_has_overflow_serial,
)
from ._norm import (
    make_clip_grad_norm, make_get_weight_norm, make_global_norm,
    make_zero_grad_norm_direct, make_zero_scaled_global_norm,
    make_zero_unscale_and_clip_grads,
)

SUPPORTED_VERSIONS = frozenset(("0.19.7",))
UPSTREAM_COMMIT = "f5af15c2b4da10411e340850c00ba0cb5b14fd87"
SOURCE_SHA256 = {
    "deepspeed.ops.adam.fused_adam": "e7f24193f52f04572738bd3f84faf94951404e69a6287148955491d5a9beb017",
    "deepspeed.ops.adam.cpu_adam": "8a65f2a4b90df3e25cc0d21f81c53e10c3f5fffffa5178c2a7bd91c065641cac",
    "deepspeed.compile": "f838aeb1b3edfc152d1c80e3c55b4c88b12e14351be80366ebbd6a7cbb945d56",
    "deepspeed.runtime.engine": "2ec177075887663b31be6e14cf1d519e26fcb98fff2524b8160197bcc45ab216",
    "deepspeed.comm.torch": "5a926f19355689ae145b976f831e2e8c066d64bd8949a2ad3b80a6876a021451",
    "deepspeed.elasticity.utils": "fa66cffd55fe492b2d64aac4a748641707b3aa5f6990012fc71dc1c4c3b6fa27",
    "deepspeed.utils.torch": "3482342c7dbbb1d2aade2a937ea0e93d51dbf12371c014ba534beee34f66dc46",
    "deepspeed.utils.pin_memory": "35bb72618875a1adddfb6ae0fe931ed4700da09d7e3e8a9c533675aedd29922d",
    "deepspeed.runtime.utils": "7abe78ded0be93f1ac41bc6cfde6035ac594cf8857784d96027e910236db9c67",
    "deepspeed.runtime.fp16.unfused_optimizer": "f73069db3d78f50b34f032d94758e694bc5f27391c01aa7290ce604b4c80e487",
    "deepspeed.runtime.zero.stage_1_and_2": "f878e5677ab1da63e905e221e0a4d6f7e8f06851adbc03f016b80bb4dd315a7f",
    "deepspeed.utils.debug": "03b6a1e46c5014c0cb935f5e700e43d38ffa053424ebfdc66361c520d13bd0ec",
    "deepspeed.model_implementations.features.cuda_graph": "f8a8082dc86de6ac3f6b2cc8d02a923c6185a2a64a1c6f04e424df0fc002830f",
    "deepspeed.ops.transformer.inference.diffusers_attention": "c6e1b679d4bf14297021015b04eed93486e00ab84a08e81c9e29d695f3dce0ed",
    "deepspeed.ops.transformer.inference.op_binding.pad_transform": "765c669851a6634c6751408e3400eeda51f898c9c71f8296be6d6876f1274c07",
    "deepspeed.ops.op_builder.npu.no_impl": "a999dbc9207330b2d4acc95957ae7a3dd87c4c67c464a34008a7660fab93f61a",
    "deepspeed.ops.op_builder.npu.async_io": "1a8ba6c90b0f902c7b49c3150e361953dfdb1528730ff83727cdef9c7fc5721c",
    "deepspeed.runtime.zenflow.engine": "bd70373b80bbf5bed911ad3f590d9bf73d986c9e43384d423f19ed594f2f62a7",
    "deepspeed.runtime.zenflow.zenflow_stage_1_and_2": "f6333d6d2129cb4b0dd386b81068e5b2dc99b18a24ec9536d36c856336f54580",
    "deepspeed.runtime.zenflow.zenflow_utils": "68128f7c49d388681f5eac505462b3a4f6f141f7708998b3d9133240b5873e5b",
    "deepspeed.ops.adam.zenflow_torch_adam": "b8e896fb5bbcd37c9c7e9f810e310bfacdd940540b5a96c41ff41864de3d34ee",
    "deepspeed.profiling.flops_profiler.profiler": "dc0e648289e4fd06134ecffbb88fcae1f728474497754021c75305a053e63014",
    "deepspeed.moe.ep_kernels": "1ac17b323e641af2855579f839bfce1687d6572670cdb96e6831ad4581068365",
    "deepspeed.runtime.zero.stage3": "3d489e136832de4506a469a3b1172d3c5d4d830cc8d73077fcf6deac8b501dab",
    "deepspeed.runtime.zero.parameter_offload": "7fec7e04a5d00a56ff88029242ea12c3dcd1a48d1c08aa868137d24f01efe340",
}
_OWNER = "deepspeed.activation"


class _Unavailable:
    def __init__(self, name):
        self.name = name

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(self.name + " requires unsupported DeepCompile")

    def __getattr__(self, name):
        raise NotImplementedError(self.name + "." + name + " requires unsupported DeepCompile")

    def __getitem__(self, name):
        raise NotImplementedError(self.name + " requires unsupported DeepCompile")


def _unavailable_capability():
    return False


def _unavailable_shm():
    # None is the upstream capability protocol, selecting its actual
    # torch.distributed path instead of a PyTorch-ABI shared-memory extension.
    return None


def _register_grad_hook(parameter, hook):
    # Upstream branches on torch.__version__, selecting a private
    # AccumulateGrad path on older releases. Select the actual public API
    # capability instead; the framework version is never rewritten.
    return parameter.register_post_accumulate_grad_hook(hook)


def _init_device_mesh_by_capability(module):
    """Use the installed mesh implementation, not Torch's version number.

    Jittor reports its own compatibility release, while its DeviceMesh
    implementation supports real process groups independently of that number.
    """
    original = module.TorchBackend.init_device_mesh

    @wraps(original)
    def init_device_mesh(self, mesh_shape, mesh_dim_names):
        mesh_api = module.torch.distributed.device_mesh.init_device_mesh
        if not callable(mesh_api):
            raise RuntimeError("DeepSpeed AutoTP requires a device mesh implementation")
        mesh = mesh_api(module.get_accelerator().device_name(), mesh_shape,
                        mesh_dim_names=mesh_dim_names)
        for name in mesh_dim_names:
            if mesh.get_group(mesh_dim=name) is None:
                raise RuntimeError("DeepSpeed AutoTP device mesh has no process group for " + name)
        return mesh

    replace(module.TorchBackend, "init_device_mesh", init_device_mesh, original)


def _count_used_parameters(parameters):
    from jittor.compat.torch.gradient_task import participating_tensors
    parameters = tuple(parameters)
    try:
        return len(participating_tensors(parameters))
    except RuntimeError as error:
        if "post-accumulate backward hook" not in str(error):
            raise
        # A ZeRO-3 leaf module asks from its full-module backward hook, which
        # runs before Jittor reaches the later post-accumulate notification
        # phase.  Leaf parameters are handled separately by DeepSpeed; for the
        # remaining parameters, every trainable identity is the conservative
        # expected-hook count and prevents an early epilogue.
        seen = set()
        count = 0
        for parameter in parameters:
            key = id(parameter)
            if getattr(parameter, "requires_grad", False) and key not in seen:
                seen.add(key)
                count += 1
        return count


def _has_participation_query():
    from jittor.compat.torch.gradient_task import participating_tensors
    return callable(participating_tensors)


def _zero_partition_gradient_layout(parameter, gradient):
    """Keep a full gradient when ZeRO temporarily exposes an empty parameter."""
    shape = getattr(parameter, "ds_shape", None)
    if shape is None or getattr(parameter, "ds_status", None) is None:
        return None
    if int(parameter.numel()) != 0:
        return None
    expected = tuple(int(value) for value in shape)
    actual = tuple(int(value) for value in gradient.shape)
    return gradient if actual == expected else None


def _install_zero_gradient_layout(torch):
    try:
        from jittor.compat.torch.gradient_task import leaf_gradient_layout_scope
    except ModuleNotFoundError as error:
        if error.name == "jittor.compat.torch.gradient_task":
            return False
        raise

    original = torch.Tensor.backward

    @wraps(original)
    def backward(self, *args, **kwargs):
        with leaf_gradient_layout_scope(_zero_partition_gradient_layout):
            return original(self, *args, **kwargs)

    replace(torch.Tensor, "backward", backward, original)
    return True


def _zenflow_api_version(min_version=None, max_version=None):
    """Report the verified ZenFlow hook capability without rewriting Torch's version."""
    from packaging import version as pkg_version
    import torch

    assert min_version or max_version, "Must provide a min_version or max_version argument"
    capability_version = pkg_version.parse("2.1")
    if not callable(getattr(torch.Tensor, "register_post_accumulate_grad_hook", None)):
        return False
    if min_version and pkg_version.parse(str(min_version)) > capability_version:
        return False
    if max_version and pkg_version.parse(str(max_version)) < capability_version:
        return False
    return True


class _IdentityNameMap:
    """Identity-keyed parameter names for unhashable frontend tensors."""

    def __init__(self, pairs=()):
        self._names = {id(parameter): name for parameter, name in pairs}

    def __contains__(self, parameter):
        return id(parameter) in self._names

    def __getitem__(self, parameter):
        return self._names[id(parameter)]

    def get(self, parameter, default=None):
        return self._names.get(id(parameter), default)


def _parameter_grad(parameter):
    """Read the gradient published by Jittor's Torch frontend.

    Models returned by an owned Jittor factory can retain native ``jt.Var``
    parameters.  The Torch frontend publishes their gradients in
    ``_torch_grad``; the native ``grad`` descriptor intentionally raises and
    directs native callers to ``opt_grad``.  DeepSpeed is a Torch caller, so it
    must use the frontend-owned gradient slot for those parameters.
    """
    return getattr(parameter, "_torch_grad", None)


def _first_order_gradient(gradient):
    # Torch stores ordinary first-order gradients as detached tensors. Native
    # Jittor gradients still carry their construction graph, so keeping that
    # object here makes ZeRO's legal ``param.grad.mul_`` look like an in-place
    # write to a trainable leaf. DeepSpeed does not request create_graph in
    # this bridge; preserve the values while dropping the tape.
    if gradient is not None and hasattr(gradient, "detach"):
        gradient = gradient.detach()
        # Native ``Var.detach`` stops the producing op but may leave the
        # returned holder's requires-grad bit set.  DeepSpeed later scales the
        # gradient in place; make the Torch first-order-gradient contract
        # explicit even when this bridge runs before the Torch frontend has
        # replaced ``detach`` with its compatibility wrapper.
        stop_grad = getattr(gradient, "stop_grad", None)
        if callable(stop_grad):
            gradient = stop_grad()
    return gradient


def _install_stage3_first_order_gradient(module):
    """Keep ZeRO-3's reusable flat gradient outside the autograd graph.

    Jittor can reuse the same flat CPU-offload gradient holder across steps.
    The second backward may reconnect that holder to the new graph even
    though Torch's AccumulateGrad contract publishes an ordinary first-order
    gradient.  PyTorch therefore permits the following in-place unscale;
    explicitly restore the same stopped-gradient invariant before delegating
    to upstream DeepSpeed.
    """
    original = module.DeepSpeedZeroOptimizer_Stage3.unscale_and_clip_grads

    @wraps(original)
    def unscale_and_clip_grads(self, sub_group_id, total_norm):
        gradient = self.fp32_partitioned_groups_flat[sub_group_id].grad
        if gradient is not None and getattr(gradient, "requires_grad", False):
            stop_grad = getattr(gradient, "stop_grad", None)
            if callable(stop_grad):
                stop_grad()
        return original(self, sub_group_id, total_norm)

    replace(module.DeepSpeedZeroOptimizer_Stage3, "unscale_and_clip_grads",
            unscale_and_clip_grads, original)


def _install_stage3_attention_leaf_semantics(module):
    """Gather nested MultiheadAttention parameters as one ZeRO-3 unit.

    PyTorch's MultiheadAttention forward reads ``out_proj.weight`` directly
    instead of calling the child Linear module.  The Jittor frontend keeps
    parameters as direct Python attributes, so DeepSpeed's ordered-parameter
    getter cannot discover that child access dynamically.  Mark only this
    composite module as a ZeRO-3 leaf before hook registration; its recursive
    parameters are then gathered and released together, matching the upstream
    forward contract without keeping them resident between calls.
    """
    original = module.DeepSpeedZeRoOffload.__init__

    @wraps(original)
    def init(self, *args, **kwargs):
        root_module = args[0] if args else kwargs.get("module")
        if root_module is None:
            return original(self, *args, **kwargs)
        torch_nn = getattr(getattr(module, "torch", None), "nn", None)
        attention_type = getattr(torch_nn, "MultiheadAttention", None)
        if attention_type is not None:
            for child in root_module.modules():
                if isinstance(child, attention_type):
                    module.set_z3_leaf_module(child, True)
        return original(self, *args, **kwargs)

    replace(module.DeepSpeedZeRoOffload, "__init__", init, original)


def _set_parameter_grad(parameter, gradient):
    gradient = _first_order_gradient(gradient)
    object.__setattr__(parameter, "_torch_grad", gradient)


def _parameter_data(parameter):
    # Native Jittor parameters can be device-resident without an explicit
    # placement marker. A storage alias then loses the only effective device
    # context and ``zeros_like(param.data)`` allocates optimizer state on CPU.
    # DeepSpeed performs its data arithmetic under no_grad, so the parameter
    # itself is the faithful device-preserving view here.
    return parameter


def _set_parameter_data(parameter, value):
    source = value if isinstance(value, jt.Var) else jt.array(value)
    # ZeRO keeps low-precision model parameters as stable holders while it
    # writes slices produced from master-weight arithmetic back through
    # ``param.data``.  Jittor's internal update otherwise adopts the source
    # dtype, so a BF16 partition can silently become FP32 after the first
    # optimizer step.  The next backward then asks for an FP32 communication
    # bucket that DeepSpeed correctly did not create for the original BF16
    # model.  Preserve the declared low-precision dtype of partitioned model
    # parameters; ordinary Tensor.data replacement keeps its existing rules.
    target_dtype = getattr(parameter, "dtype", None)
    target_name = getattr(target_dtype, "name", str(target_dtype))
    if (getattr(parameter, "ds_id", None) is not None
            and target_name in ("float16", "bfloat16")
            and getattr(source, "dtype", None) != target_dtype):
        source = source.cast(target_dtype)
    parameter._update(source, logical_write=False)


def _install_native_tensor_bridge():
    """Expose Torch ``data``/``grad`` semantics on native Jittor parameters.

    Owned Jittor factories may return modules whose parameters remain
    ``jt.Var`` objects. DeepSpeed reads and replaces both ``parameter.data``
    and ``parameter.grad`` in optimizer, norm, and zeroing paths. The native
    descriptors instead expose NumPy data and reject ``grad`` access, so use
    the already tested Torch frontend data implementation and its gradient
    slot. Keep both bridges scoped to the adapter transaction.
    """
    missing = object()
    original_data = getattr(jt.Var, "data", missing)
    data_bridge = property(
        _parameter_data, _set_parameter_data,
        doc=getattr(original_data, "__doc__", None))
    if original_data is missing:
        active_transaction().mutate_attr(jt.Var, "data", data_bridge)
    else:
        replace(jt.Var, "data", data_bridge, original_data)

    original_grad = getattr(jt.Var, "grad", missing)
    grad_bridge = property(
        _parameter_grad, _set_parameter_grad,
        doc=getattr(original_grad, "__doc__", None))
    if original_grad is missing:
        active_transaction().mutate_attr(jt.Var, "grad", grad_bridge)
    else:
        replace(jt.Var, "grad", grad_bridge, original_grad)

    # Torch-facade parameters are a separate class from native ``jt.Var``.
    # ZeRO's flattened FP32 master parameter uses that facade, then assigns a
    # freshly flattened first-order gradient and scales it in place.  Route
    # that assignment through the same detached-gradient contract while this
    # DeepSpeed adapter is active.
    import torch
    frontend_grad = getattr(torch.Tensor, "grad", missing)
    if (isinstance(frontend_grad, property)
            and frontend_grad.fget is not None
            and frontend_grad.fset is not None):
        def set_frontend_grad(parameter, gradient):
            if gradient is not None:
                gradient = _first_order_gradient(gradient)
            return frontend_grad.fset(parameter, gradient)

        frontend_bridge = property(
            frontend_grad.fget, set_frontend_grad, frontend_grad.fdel,
            frontend_grad.__doc__)
        replace(torch.Tensor, "grad", frontend_bridge, frontend_grad)


class _JittorPinnedMemory:
    """DeepSpeed native-pin protocol backed by Torch frontend host copies.

    The upstream helper builds a CUDA-only C++ ABI extension even though NPU
    pinning only needs host tensors.  Jittor's frontend already owns the host
    copy and pinned-state contract, so route the protocol through it on every
    backend instead of attempting to compile CUDA on an Ascend node.
    """
    _registration_lock = threading.Lock()
    _registered_host_pages = {}

    @staticmethod
    def _registration_enabled():
        value = os.environ.get(
            "DS_PIN_MEMORY_REGISTER_DEVICE", "1").strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        raise ValueError(
            "DS_PIN_MEMORY_REGISTER_DEVICE must be one of: "
            "1, 0, true, false, yes, no, on, off")

    @staticmethod
    def _nbytes(tensor):
        return int(tensor.numel()) * int(tensor.element_size())

    @staticmethod
    def _lock_host(pointer, nbytes):
        if not nbytes:
            return
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        libc.mlock.restype = ctypes.c_int
        if libc.mlock(ctypes.c_void_p(pointer), ctypes.c_size_t(nbytes)) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    @staticmethod
    def _unlock_host(pointer, nbytes):
        if not nbytes:
            return True
        libc = ctypes.CDLL(None, use_errno=True)
        libc.munlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        libc.munlock.restype = ctypes.c_int
        return libc.munlock(
            ctypes.c_void_p(pointer), ctypes.c_size_t(nbytes)) == 0

    @classmethod
    def _register_host(cls, pointer, nbytes):
        compiler = getattr(jt, "compiler", None)
        if not nbytes or not bool(getattr(compiler, "has_acl", False)):
            return ()
        page_size = int(os.sysconf("SC_PAGESIZE"))
        page_pointer = int(pointer) - int(pointer) % page_size
        page_end = ((int(pointer) + int(nbytes) + page_size - 1)
                    // page_size) * page_size
        acl = ctypes.CDLL("libascendcl.so")
        register = acl.aclrtHostRegisterV2
        register.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32)
        register.restype = ctypes.c_int
        # CANN requires the host address to be 4-KiB page aligned.  Request
        # both pinning and device mapping for an ordinary Jittor CPU buffer;
        # flag zero is rejected by current 910B runtimes with 107000.
        flags = 0x10000000 | 0x2
        acquired = []
        with cls._registration_lock:
            try:
                for page in range(page_pointer, page_end, page_size):
                    count = cls._registered_host_pages.get(page, 0)
                    if not count:
                        result = int(register(
                            ctypes.c_void_p(page),
                            ctypes.c_uint64(page_size),
                            ctypes.c_uint32(flags)))
                        if result != 0:
                            raise RuntimeError(
                                "aclrtHostRegisterV2 failed with status %d" % result)
                    cls._registered_host_pages[page] = count + 1
                    acquired.append(page)
            except Exception:
                cls._release_registered_pages(acquired, acl=acl)
                raise
        return tuple(acquired)

    @classmethod
    def _release_registered_pages(cls, pages, acl=None):
        if not pages:
            return True
        acl = acl or ctypes.CDLL("libascendcl.so")
        unregister = acl.aclrtHostUnregister
        unregister.argtypes = (ctypes.c_void_p,)
        unregister.restype = ctypes.c_int
        success = True
        for page in reversed(tuple(pages)):
            count = cls._registered_host_pages.get(page, 0)
            if count > 1:
                cls._registered_host_pages[page] = count - 1
            elif count == 1:
                if int(unregister(ctypes.c_void_p(page))) == 0:
                    cls._registered_host_pages.pop(page, None)
                else:
                    success = False
        return success

    @classmethod
    def _unregister_host(cls, pointer, nbytes=None):
        compiler = getattr(jt, "compiler", None)
        if not bool(getattr(compiler, "has_acl", False)):
            return True
        page_size = int(os.sysconf("SC_PAGESIZE"))
        page_pointer = int(pointer) - int(pointer) % page_size
        if nbytes is None:
            pages = (page_pointer,)
        else:
            page_end = ((int(pointer) + int(nbytes) + page_size - 1)
                        // page_size) * page_size
            pages = tuple(range(page_pointer, page_end, page_size))
        with cls._registration_lock:
            return cls._release_registered_pages(pages)

    def _mark_native(self, tensor, pointer, nbytes, registered_pages):
        tensor._jittor_deepspeed_native_pinned = True
        tensor._jittor_deepspeed_pin_pointer = int(pointer)
        tensor._jittor_deepspeed_pin_nbytes = int(nbytes)
        tensor._jittor_deepspeed_device_registered = bool(registered_pages)
        return tensor

    def pin(self, tensor, make_copy=True, match_shape=True):
        shape = tensor.shape if match_shape else (tensor.numel(), )
        if make_copy:
            result = tensor.reshape(shape).cpu().clone()
        else:
            result = tensor.new_empty(shape, device="cpu")
        pointer = int(result.data_ptr())
        nbytes = self._nbytes(result)
        self._lock_host(pointer, nbytes)
        registered_pages = ()
        try:
            if self._registration_enabled():
                registered_pages = self._register_host(pointer, nbytes)
        except Exception:
            self._unlock_host(pointer, nbytes)
            raise
        return self._mark_native(result, pointer, nbytes, registered_pages)

    def pin_empty(self, example, shape):
        return self.pin(example.new_empty(shape, device="cpu"))

    @staticmethod
    def is_pinned(tensor):
        return bool(getattr(
            tensor, "_jittor_deepspeed_native_pinned", False))

    def unpin(self, tensor):
        pointer = getattr(tensor, "_jittor_deepspeed_pin_pointer", None)
        nbytes = int(getattr(
            tensor, "_jittor_deepspeed_pin_nbytes", 0) or 0)
        registered = bool(getattr(
            tensor, "_jittor_deepspeed_device_registered", False))
        if pointer is not None and registered:
            if not self._unregister_host(int(pointer), nbytes):
                return False
        unlocked = True
        if pointer is not None:
            unlocked = self._unlock_host(int(pointer), nbytes)
        try:
            tensor._jittor_deepspeed_native_pinned = False
            tensor._jittor_deepspeed_device_registered = False
        except (AttributeError, TypeError):
            pass
        return unlocked


_JITTOR_NATIVE_PINS = _JittorPinnedMemory()


def _get_jittor_native_pinned_memory():
    return _JITTOR_NATIVE_PINS


def _get_active_jittor_native_pinned_memory():
    backend = os.environ.get("DS_PIN_MEMORY_BACKEND", "torch").strip().lower()
    return _JITTOR_NATIVE_PINS if backend == "native" else None


def _cuda_norm_allowed(capability):
    cuda = capability.accelerator("cuda")
    return bool(cuda.enabled and cuda.evidence.get("build_backend") == "cuda")


def _install_accelerator_fp64_capability(deepspeed_module):
    """Report the ACL backend's real dtype capability to DeepSpeed ZeRO."""
    compiler = getattr(jt, "compiler", None)
    if not bool(getattr(compiler, "has_acl", False)):
        return
    get_accelerator = getattr(deepspeed_module, "get_accelerator", None)
    if not callable(get_accelerator):
        accelerator_module = sys.modules.get("deepspeed.accelerator")
        get_accelerator = getattr(accelerator_module, "get_accelerator", None)
    if not callable(get_accelerator):
        return
    accelerator = get_accelerator()
    accelerator_type = type(accelerator)
    original = getattr(accelerator_type, "is_fp64_supported", None)
    if not callable(original):
        return

    def is_fp64_supported(self):
        return False

    replace(accelerator_type, "is_fp64_supported", is_fp64_supported, original)


def _install_finite_check(module):
    cuda_ok = _cuda_norm_allowed(jt.capability)
    original = module.has_inf_or_nan
    replacement = make_has_inf_or_nan(
        module, original, cuda_allowed=cuda_ok)
    replace(module, "has_inf_or_nan", replacement, original)
    replace_bound_aliases(
        "deepspeed", "has_inf_or_nan", original, replacement)
    checker = getattr(module, "CheckOverflow", None)
    if checker is not None and hasattr(checker, "has_overflow_serial"):
        orig_serial = checker.has_overflow_serial
        rep_serial = make_check_overflow_serial(
            module, orig_serial, cuda_allowed=cuda_ok)
        replace(checker, "has_overflow_serial", rep_serial, orig_serial)


def _install_global_norm(module):
    cuda_ok = _cuda_norm_allowed(jt.capability)
    original = module.get_global_norm_of_tensors
    replacement = make_global_norm(
        module, original, cuda_allowed=cuda_ok)
    replace(module, "get_global_norm_of_tensors", replacement, original)
    # A circular import may already have bound an alias while utils executed.
    # Later from-imports naturally see the replacement; do not eagerly import
    # bf16_optimizer here. All existing aliases share transaction ownership.
    replace_bound_aliases("deepspeed", "get_global_norm_of_tensors",
                          original, replacement)
    orig_weight_norm = getattr(module, "get_weight_norm", None)
    if callable(orig_weight_norm):
        rep_weight_norm = make_get_weight_norm(
            module, orig_weight_norm, cuda_allowed=cuda_ok)
        replace(module, "get_weight_norm", rep_weight_norm, orig_weight_norm)
        replace_bound_aliases("deepspeed", "get_weight_norm",
                              orig_weight_norm, rep_weight_norm)
    orig_clip = getattr(module, "clip_grad_norm_", None)
    if callable(orig_clip):
        rep_clip = make_clip_grad_norm(
            module, orig_clip, cuda_allowed=cuda_ok)
        replace(module, "clip_grad_norm_", rep_clip, orig_clip)
        replace_bound_aliases("deepspeed", "clip_grad_norm_",
                              orig_clip, rep_clip)


def _install_zero_stage12_fast_paths(module):
    """Batch ZeRO Stage 1/2 norm, overflow, clip, and alias-verified weight sync."""
    cuda_ok = _cuda_norm_allowed(jt.capability)
    zero_cls = module.DeepSpeedZeroOptimizer
    for attr, factory in (
        ("get_grad_norm_direct", make_zero_grad_norm_direct),
        ("scaled_global_norm", make_zero_scaled_global_norm),
        ("unscale_and_clip_grads", make_zero_unscale_and_clip_grads),
        ("has_overflow_partitioned_grads_serial", make_zero_has_overflow_partitioned_grads_serial),
        ("has_overflow_serial", make_zero_has_overflow_serial),
    ):
        original = getattr(zero_cls, attr, None)
        if callable(original):
            replace(zero_cls, attr, factory(module, original, cuda_allowed=cuda_ok), original)
    orig_update = getattr(zero_cls, "_update_model_bit16_weights", None)
    if callable(orig_update):
        @wraps(orig_update)
        def fast_update_model_bit16_weights(self, group_index):
            flat_group = self.bit16_groups_flat[group_index]
            if flat_group.is_contiguous():
                base_ptr = flat_group.data_ptr()
                elem_size = flat_group.element_size()
                rr_groups = self.round_robin_bit16_groups[group_index]
                rr_meta = self.round_robin_bit16_meta[group_index]
                rr_offsets = self.round_robin_bit16_offsets[group_index]
                indices = self.round_robin_bit16_indices[group_index]
                aligned = True
                for p, meta, offset in zip(rr_groups, rr_meta, rr_offsets):
                    if (p.data_ptr() != base_ptr + offset * elem_size
                            or p.shape != meta.shape
                            or not p.is_contiguous()):
                        aligned = False
                        break
                if aligned:
                    for param_index, param in enumerate(self.bit16_groups[group_index]):
                        rr_p = rr_groups[indices[param_index]]
                        if (param.data_ptr() != rr_p.data_ptr()
                                or param.shape != rr_p.shape
                                or not param.is_contiguous()):
                            aligned = False
                            break
                if aligned:
                    return
            return orig_update(self, group_index)
        replace(zero_cls, "_update_model_bit16_weights", fast_update_model_bit16_weights, orig_update)


def _install_unfused_optimizer_fast_paths(module):
    """Avoid quadratic slot-cache rebuilds and no-op 1.0 scaling in ZeRO-0 FP16/BF16."""
    opt_cls = module.FP16_UnfusedOptimizer
    orig_zero_grad = opt_cls.zero_grad

    @wraps(orig_zero_grad)
    def fast_zero_grad(self, set_to_none=True):
        if not set_to_none:
            return orig_zero_grad(self, set_to_none=set_to_none)
        inner = getattr(self, "optimizer", None)
        slots = vars(inner).get("_torch_param_slots") if inner is not None else None
        added = []
        if isinstance(slots, dict):
            for group in self.fp16_groups:
                for p in group:
                    pid = id(p)
                    if pid not in slots:
                        slots[pid] = ()
                        added.append(pid)
        try:
            return orig_zero_grad(self, set_to_none=set_to_none)
        finally:
            for pid in added:
                slots.pop(pid, None)

    replace(opt_cls, "zero_grad", fast_zero_grad, orig_zero_grad)

    cuda_ok = _cuda_norm_allowed(jt.capability)
    orig_unscale = opt_cls.unscale_and_clip_grads

    @wraps(orig_unscale)
    def fast_unscale_and_clip_grads(self, total_norm, apply_scale=True):
        cur_scale = self.loss_scale_config.cur_scale
        combined_scale = cur_scale
        if self.clip_grad > 0.:
            clip = ((total_norm / cur_scale) + 1e-6) / self.clip_grad
            if clip > 1:
                combined_scale = clip * cur_scale
        if apply_scale and combined_scale == 1.0:
            return combined_scale
        if apply_scale and cuda_ok and cur_scale == 1.0 and self.clip_grad > 0.:
            torch = module.torch
            clip_fn = getattr(getattr(getattr(torch, "nn", None), "utils", None),
                              "clip_grads_with_norm_", None)
            if callable(clip_fn):
                allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
                params_with_grads = []
                device = None
                ok = True
                for group in self.fp32_groups:
                    for param in group:
                        g = param.grad
                        if g is None:
                            continue
                        if not torch.is_tensor(g) or g.is_sparse or g.dtype not in allowed_dtypes:
                            ok = False
                            break
                        if device is None:
                            if g.device.type != "cuda":
                                ok = False
                                break
                            device = g.device
                        elif g.device != device:
                            ok = False
                            break
                        params_with_grads.append(param)
                    if not ok:
                        break
                if ok and params_with_grads:
                    norm_tensor = (
                        total_norm if torch.is_tensor(total_norm)
                        else torch.tensor(float(total_norm), dtype=torch.float32, device=device)
                    )
                    clip_fn(params_with_grads, float(self.clip_grad), norm_tensor)
                    return combined_scale
        return orig_unscale(self, total_norm, apply_scale=apply_scale)

    replace(opt_cls, "unscale_and_clip_grads",
            fast_unscale_and_clip_grads, orig_unscale)


def _source_version(root):
    metadata = root / "git_version_info_installed.py"
    if not metadata.is_file():
        raise UnsupportedAdapterVersion("DeepSpeed must be installed from its pinned source")
    for node in ast.parse(metadata.read_text(encoding="utf8")).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "version" for target in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise UnsupportedAdapterVersion("DeepSpeed source version is missing")


def _check_source(name, source):
    if hashlib.sha256(source.encode("utf8")).hexdigest() != SOURCE_SHA256[name]:
        raise UnsupportedAdapterVersion("DeepSpeed source contract changed: " + name)


def _transform(name, source, filename):
    _check_source(name, source)
    if name == "deepspeed.runtime.engine":
        original = "self.param_names = {param: name for name, param in model.named_parameters()}"
        replacement = (
            "self.param_names = _JittorIdentityNameMap("
            "(param, name) for name, param in model.named_parameters())"
        )
        if source.count(original) != 1:
            raise UnsupportedAdapterVersion("DeepSpeed parameter-name map contract changed")
        source = source.replace(original, replacement)
    tree = ast.parse(source, filename=filename)
    unavailable = ({"_JittorIdentityNameMap": _IdentityNameMap}
                   if name == "deepspeed.runtime.engine" else {})
    for index, node in enumerate(tree.body):
        if not isinstance(node, ast.ImportFrom):
            continue
        target = ((name == "deepspeed.compile" and node.module == "util") or
                  (name == "deepspeed.runtime.engine" and
                   (node.module or "").startswith("deepspeed.compile") and
                   node.module != "deepspeed.compile.z3_eager_fallback"))
        zenflow_version = (
            name == "deepspeed.ops.adam.zenflow_torch_adam"
            and node.module == "deepspeed.utils.torch"
            and len(node.names) == 1
            and node.names[0].name == "required_torch_version"
        )
        if target or zenflow_version:
            for alias in node.names:
                binding = alias.asname or alias.name
                if zenflow_version:
                    unavailable[binding] = _zenflow_api_version
                else:
                    unavailable[binding] = (
                        _unavailable_capability if binding == "is_deepcompile_supported"
                        else _Unavailable(node.module + "." + alias.name)
                    )
            tree.body[index] = ast.copy_location(ast.Pass(), node)
    return compile(tree, filename, "exec"), unavailable


def _guard_engine(module):
    from ._deepcompile import install_engine
    install_engine(module, replace)


def _record_imports(module, before):
    # A source-transformed package must be removed as a whole on rollback:
    # unmodified sibling modules may hold aliases of its Engine class.
    loaded = {name: value for name, value in tuple(sys.modules.items())
              if (name == "deepspeed" or name.startswith("deepspeed."))
              and (name not in before or name == module.__name__)}
    missing = object()
    parent_aliases = {}
    for name in loaded:
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            parent_aliases[name] = vars(parent).get(child, missing)
    def undo():
        conflicts = []
        for name, value in sorted(loaded.items(), key=lambda item: item[0].count("."), reverse=True):
            current = sys.modules.get(name)
            if current is not value:
                conflicts.append(name)
                continue
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None:
                expected = parent_aliases.get(name, missing)
                current_alias = vars(parent).get(child, missing)
                if current_alias is not expected:
                    conflicts.append(name + " parent alias")
                elif current_alias is value:
                    delattr(parent, child)
            sys.modules.pop(name)
        if conflicts:
            raise TransactionConflict("DeepSpeed modules replaced externally: " + ", ".join(conflicts))
    active_transaction().record_undo(undo)


def _install_flops_profiler(module):
    """Profile only functionals implemented by the active frontend."""
    bindings = (
        ("linear", "_linear_flops_compute"),
        ("conv1d", "_conv_flops_compute"),
        ("conv2d", "_conv_flops_compute"),
        ("conv3d", "_conv_flops_compute"),
        ("conv_transpose1d", "_conv_trans_flops_compute"),
        ("conv_transpose2d", "_conv_trans_flops_compute"),
        ("conv_transpose3d", "_conv_trans_flops_compute"),
        ("relu", "_relu_flops_compute"),
        ("prelu", "_prelu_flops_compute"),
        ("elu", "_elu_flops_compute"),
        ("leaky_relu", "_leaky_relu_flops_compute"),
        ("relu6", "_relu6_flops_compute"),
        ("silu", "_silu_flops_compute"),
        ("gelu", "_gelu_flops_compute"),
        ("batch_norm", "_batch_norm_flops_compute"),
        ("layer_norm", "_layer_norm_flops_compute"),
        ("instance_norm", "_instance_norm_flops_compute"),
        ("group_norm", "_group_norm_flops_compute"),
        ("avg_pool1d", "_pool_flops_compute"),
        ("avg_pool2d", "_pool_flops_compute"),
        ("avg_pool3d", "_pool_flops_compute"),
        ("max_pool1d", "_pool_flops_compute"),
        ("max_pool2d", "_pool_flops_compute"),
        ("max_pool3d", "_pool_flops_compute"),
        ("adaptive_avg_pool1d", "_pool_flops_compute"),
        ("adaptive_avg_pool2d", "_pool_flops_compute"),
        ("adaptive_avg_pool3d", "_pool_flops_compute"),
        ("adaptive_max_pool1d", "_pool_flops_compute"),
        ("adaptive_max_pool2d", "_pool_flops_compute"),
        ("adaptive_max_pool3d", "_pool_flops_compute"),
        ("upsample", "_upsample_flops_compute"),
        ("interpolate", "_upsample_flops_compute"),
        ("softmax", "_softmax_flops_compute"),
        ("embedding", "_embedding_flops_compute"),
        ("scaled_dot_product_attention", "_attn_flops_compute"),
    )

    def patch_functionals():
        for name, compute_name in bindings:
            function = getattr(module.F, name, None)
            compute = getattr(module, compute_name, None)
            if function is not None and compute is not None:
                setattr(module.F, name, module.wrapFunc(function, compute))

    def reload_functionals():
        for name, _ in bindings:
            function = getattr(module.F, name, None)
            key = getattr(function, "__str__", None)
            if key in module.old_functions:
                setattr(module.F, name, module.old_functions[key])

    replace(module, "_patch_functionals", patch_functionals,
            module._patch_functionals)
    replace(module, "_reload_functionals", reload_functionals,
            module._reload_functionals)


def _install_debug_name_map(module):
    """Keep DeepSpeed debug names for Jittor variables without weakrefs.

    ``jt.Var`` is a native extension type which cannot be the target of
    ``weakref.finalize``. DeepSpeed's map stores only ``id -> name`` and is
    cleared whenever a model snapshot is rebuilt, so retaining that entry
    without a finalizer neither owns nor pins the variable.
    """
    original = module.WeakIdNameMap.__setitem__

    @wraps(original)
    def setitem(self, obj, name):
        try:
            return original(self, obj, name)
        except TypeError as error:
            if "weak reference" not in str(error):
                raise
            key = id(obj)
            self._names[key] = name
            finalizer = self._finalizers.pop(key, None)
            if finalizer is not None:
                finalizer.detach()

    replace(module.WeakIdNameMap, "__setitem__", setitem, original)


def _disable_unsupported_cuda_graphs(module):
    """Keep DeepSpeed inference eager when Jittor has no CUDA graph replay."""
    original = module.CUDAGraph.__init__

    @wraps(original)
    def initialize(self, enable_cuda_graph=False):
        return original(self, enable_cuda_graph=False)

    replace(module.CUDAGraph, "__init__", initialize, original)


class _EagerDiffusersAttention:
    """Numerically equivalent fallback for DeepSpeed's Triton-only kernel."""

    def __call__(self, query, key, value, scale, _triangular):
        import torch
        # Compatibility tensors may carry the requested CUDA device while an
        # unplaced intermediate still owns CPU storage. ``to`` can therefore
        # regard the request as a no-op; ``cuda`` performs the residency move.
        key = key.transpose(-1, -2).clone()
        value = value.clone()
        key.migrate_to_gpu()
        value.migrate_to_gpu()
        scores = torch.matmul(query, key) * scale
        return torch.matmul(torch.softmax(scores, dim=-1), value)


def _install_diffusers_attention_fallback(module):
    # The pinned implementation unconditionally instantiates its Triton flash
    # attention helper. Jittor intentionally advertises only its small traced
    # Triton subset, so use the module's own eager attention equation instead.
    replace(module, "triton_flash_attn", _EagerDiffusersAttention,
            module.triton_flash_attn)


def _install_pad_transform_residency(module):
    """Keep the fallback Q/K/V tuple on the active CUDA device."""
    original = module.PadTransformOp.forward

    @wraps(original)
    def forward(self, query, key, value, heads, do_flash_attn):
        outputs = original(self, query, key, value, heads, do_flash_attn)
        if not jt.flags.use_cuda:
            return outputs
        resident = []
        for tensor in outputs:
            moved = tensor.clone()
            moved.migrate_to_gpu()
            resident.append(moved)
        return tuple(resident)

    replace(module.PadTransformOp, "forward", forward, original)


def _install_expert_parallel_fallback(module):
    """Select DeepSpeed's tensor implementation for unsupported Triton kernels.

    Jittor exposes a deliberately small Triton compatibility subset for 1-D
    elementwise kernels.  Importing that module therefore succeeds, but the
    expert permutation kernel uses nested, data-dependent loops and cannot be
    executed by that subset.  DeepSpeed already ships an equivalent tensor
    fallback; advertise the kernel-level capability accurately so it is used.
    """
    replace(module, "_TRITON_AVAILABLE", False, module._TRITON_AVAILABLE)


def _install_npu_unimplemented_capability(module):
    """Do not advertise builders whose NPU load path is explicitly absent."""
    builder = module.NotImplementedBuilder
    original = builder.is_compatible

    def is_compatible(self, verbose=False):
        return False

    replace(builder, "is_compatible", is_compatible, original)


def _install_npu_async_io_capability(module):
    """Reject the CUDA-only Torch ABI build path for Jittor on Ascend.

    DeepSpeed's NPU builder contains CPU AIO sources, but its load path first
    builds a pin-memory Torch extension.  Jittor's extension bridge is CUDA
    specific, so advertising this builder on an ACL runtime reaches a bogus
    CUDA-architecture probe before any I/O occurs.  The ordinary checkpoint
    path does not require AIO and correctly skips optional builders whose
    capability probe is false.
    """
    builder = module.AsyncIOBuilder
    original = builder.is_compatible

    def is_compatible(self, verbose=False):
        return False

    replace(builder, "is_compatible", is_compatible, original)


def _install_zenflow_acl_graph_boundary(module):
    """Finish selective-gradient reads before ZenFlow rewrites their storage.

    Jittor keeps the selected-gradient gather and reduction graph lazy. The
    following ZenFlow writeback reuses those buffers, which is safe on eager
    Torch but can invalidate an ACL execution plan that still reads them.
    Materialize that graph at the ownership boundary; CUDA keeps its ordinary
    asynchronous path.
    """
    optimizer = module.ZenFlowZeroOptimizer
    original = optimizer._process_selected_fp32_groups_grad

    @wraps(original)
    def process_selected_fp32_groups_grad(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        runtime = getattr(jt, "runtime", None)
        if bool(getattr(runtime, "use_acl", 0)):
            jt.sync_all()
        return result

    replace(
        optimizer,
        "_process_selected_fp32_groups_grad",
        process_selected_fp32_groups_grad,
        original,
    )


class _Loader(importlib.abc.Loader):
    def __init__(self, original, name, version):
        self.original, self.name, self.version = original, name, version

    def create_module(self, spec):
        return self.original.create_module(spec)

    @owned_runtime_hook(_OWNER)
    def exec_module(self, module):
        before = set(sys.modules)
        try:
            if self.name == "deepspeed":
                require_version("deepspeed", SUPPORTED_VERSIONS, source_version=self.version)
                self.original.exec_module(module)
                require_version("deepspeed", SUPPORTED_VERSIONS)
                _install_accelerator_fp64_capability(module)
            else:
                source = self.original.get_source(self.name)
                _check_source(self.name, source)
                if self.name in ("deepspeed.compile", "deepspeed.runtime.engine",
                                  "deepspeed.ops.adam.zenflow_torch_adam"):
                    code, bindings = _transform(self.name, source, module.__file__)
                    vars(module).update(bindings)
                    exec(code, vars(module))
                    if self.name == "deepspeed.runtime.engine":
                        _guard_engine(module)
                else:
                    self.original.exec_module(module)
                    if self.name == "deepspeed.ops.adam.fused_adam":
                        from ._fused_adam import cuda_fused_adam_builder
                        builder = module.FusedAdamBuilder
                        replace(module, "FusedAdamBuilder",
                                cuda_fused_adam_builder(builder), builder)
                        return
                    if self.name == "deepspeed.ops.adam.cpu_adam":
                        from ._fused_adam import cpu_adam_builder
                        builder = module.CPUAdamBuilder
                        replace(module, "CPUAdamBuilder",
                                cpu_adam_builder(builder), builder)
                        return
                    if self.name == "deepspeed.runtime.zenflow.zenflow_utils":
                        from ._fused_adam import start_zenflow_optimizer_synchronously
                        replace(module, "start_optimizer_process",
                                start_zenflow_optimizer_synchronously,
                                module.start_optimizer_process)
                        return
                    if self.name == "deepspeed.runtime.zenflow.zenflow_stage_1_and_2":
                        _install_zenflow_acl_graph_boundary(module)
                        return
                    if self.name == "deepspeed.runtime.utils":
                        replace(module, "count_used_parameters_in_backward", _count_used_parameters,
                                module.count_used_parameters_in_backward)
                        replace(module, "check_internal_apis_for_count_used_parameters", _has_participation_query,
                                module.check_internal_apis_for_count_used_parameters)
                        _install_finite_check(module)
                        _install_global_norm(module)
                        return
                    if self.name == "deepspeed.runtime.zero.stage_1_and_2":
                        _install_zero_stage12_fast_paths(module)
                        return
                    if self.name == "deepspeed.runtime.fp16.unfused_optimizer":
                        _install_unfused_optimizer_fast_paths(module)
                        return
                    if self.name == "deepspeed.utils.pin_memory":
                        replace(module, "get_native_pinned_memory",
                                _get_jittor_native_pinned_memory,
                                module.get_native_pinned_memory)
                        replace(module, "get_active_native_pinned_memory",
                                _get_active_jittor_native_pinned_memory,
                                module.get_active_native_pinned_memory)
                        return
                    if self.name == "deepspeed.profiling.flops_profiler.profiler":
                        _install_flops_profiler(module)
                        return
                    if self.name == "deepspeed.utils.debug":
                        _install_debug_name_map(module)
                        return
                    if self.name == "deepspeed.model_implementations.features.cuda_graph":
                        _disable_unsupported_cuda_graphs(module)
                        return
                    if self.name == "deepspeed.ops.transformer.inference.diffusers_attention":
                        _install_diffusers_attention_fallback(module)
                        return
                    if self.name == "deepspeed.ops.transformer.inference.op_binding.pad_transform":
                        _install_pad_transform_residency(module)
                        return
                    if self.name == "deepspeed.moe.ep_kernels":
                        _install_expert_parallel_fallback(module)
                        return
                    if self.name == "deepspeed.ops.op_builder.npu.no_impl":
                        _install_npu_unimplemented_capability(module)
                        return
                    if self.name == "deepspeed.ops.op_builder.npu.async_io":
                        _install_npu_async_io_capability(module)
                        return
                    if self.name == "deepspeed.runtime.zero.stage3":
                        _install_stage3_first_order_gradient(module)
                        return
                    if self.name == "deepspeed.runtime.zero.parameter_offload":
                        _install_stage3_attention_leaf_semantics(module)
                        return
                    name, replacement = {
                        "deepspeed.runtime.zenflow.engine": (
                            "required_torch_version",
                            _zenflow_api_version,
                        ),
                        "deepspeed.comm.torch": ("build_shm_op", _unavailable_shm),
                        "deepspeed.elasticity.utils": ("is_torch_elastic_compatible", _unavailable_capability),
                        "deepspeed.utils.torch": ("register_grad_hook", _register_grad_hook),
                    }[self.name]
                    replace(module, name, replacement, getattr(module, name))
                    if self.name == "deepspeed.comm.torch":
                        _init_device_mesh_by_capability(module)
        finally:
            if self.name == "deepspeed":
                _record_imports(module, before)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, root, version):
        self.root, self.version = root, version

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "deepspeed" and fullname not in SOURCE_SHA256:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not callable(getattr(spec.loader, "get_source", None)):
            raise UnsupportedAdapterVersion("DeepSpeed needs its pinned Python source: " + fullname)
        if self.root not in Path(spec.origin).resolve().parents:
            raise UnsupportedAdapterVersion("DeepSpeed import source changed after adapter activation")
        spec.loader = _Loader(spec.loader, fullname, self.version)
        return spec


def arm(transaction=None):
    """Validate installed source before arming; activate only in shim processes."""
    with runtime_hook(_OWNER, parent_transaction=transaction):
        return _arm()


def _arm():
    import jittor
    import torch
    if not issubclass(torch.Tensor, jittor.Var):
        raise RuntimeError("DeepSpeed adapter requires the active Jittor Torch frontend")
    existing = [finder for finder in sys.meta_path if isinstance(finder, _Finder)]
    if existing:
        return True
    if any(name == "deepspeed" or name.startswith("deepspeed.") for name in sys.modules):
        raise UnsupportedAdapterVersion("Activate the DeepSpeed adapter before importing DeepSpeed")
    spec = importlib.machinery.PathFinder.find_spec("deepspeed")
    if spec is None:
        raise ModuleNotFoundError("DeepSpeed is not installed", name="deepspeed")
    root = Path(spec.origin).resolve().parent
    version = _source_version(root)
    require_version("deepspeed", SUPPORTED_VERSIONS, source_version=version)
    for name in SOURCE_SHA256:
        relative = name.split(".")[1:]
        path = root.joinpath(*relative).with_suffix(".py")
        if name == "deepspeed.compile":
            path = root / "compile" / "__init__.py"
        _check_source(name, path.read_text(encoding="utf8"))
    _install_zero_gradient_layout(torch)
    _install_native_tensor_bridge()
    finder = _Finder(root, version)
    sys.meta_path.insert(0, finder)
    def undo():
        if not sys.meta_path or sys.meta_path[0] is not finder:
            raise TransactionConflict("DeepSpeed finder moved or replaced externally")
        sys.meta_path.pop(0)
    active_transaction().record_undo(undo)
    return True
