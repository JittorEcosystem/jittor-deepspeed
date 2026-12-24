"""Public-Torch norm expressions for pinned DeepSpeed utilities."""
from functools import wraps
import math

_ZERO_SENTINEL_CACHE = {}
_NEG_ONE_SENTINEL_CACHE = {}


class _GradRef:
    """Minimal holder exposing ``.grad`` for public ``clip_grads_with_norm_``."""

    __slots__ = ("grad",)

    def __init__(self, grad):
        self.grad = grad


def _zero_sentinel(torch, dtype, device):
    key = (id(torch), str(dtype), str(device))
    cached = _ZERO_SENTINEL_CACHE.get(key)
    if cached is not None:
        return cached
    sentinel = torch.zeros((1,), dtype=dtype, device=device)
    _ZERO_SENTINEL_CACHE[key] = sentinel
    return sentinel


def _neg_one_sentinel(torch, dtype, device):
    key = (id(torch), str(dtype), str(device))
    cached = _NEG_ONE_SENTINEL_CACHE.get(key)
    if cached is not None:
        return cached
    sentinel = torch.tensor(-1.0, dtype=dtype, device=device)
    _NEG_ONE_SENTINEL_CACHE[key] = sentinel
    return sentinel


def _cuda_multi_tensor_l2_norm(torch, tensors, *, target_dtype=None):
    """Compute FP32/FP64 L2 norm across dense CUDA tensors via public get_total_norm."""
    utils_mod = getattr(getattr(torch, "nn", None), "utils", None)
    get_total_norm = getattr(utils_mod, "get_total_norm", None)
    if not callable(get_total_norm):
        return None
    non_empty = [t for t in tensors if t.numel() > 0]
    device = tensors[0].device
    out_dtype = target_dtype if target_dtype is not None else torch.float32
    if not non_empty:
        return torch.zeros((), dtype=out_dtype, device=device)
    if target_dtype is torch.float64:
        if all(t.dtype != torch.float64 for t in non_empty):
            non_empty.append(_zero_sentinel(torch, torch.float64, device))
    elif target_dtype is torch.float32:
        if all(t.dtype != torch.float32 for t in non_empty):
            non_empty.append(_zero_sentinel(torch, torch.float32, device))
    with torch.no_grad():
        norm = get_total_norm(non_empty, norm_type=2.0)
        if target_dtype is not None and norm.dtype != target_dtype:
            norm = norm.to(dtype=target_dtype)
        return norm


def make_global_norm(module, original, *, cuda_allowed):
    """Keep unsupported utility branches with their upstream implementation."""
    torch = module.torch

    @wraps(original)
    def global_norm(input_tensors, norm_type=2, mpu=None, use_graph=False,
                    moe_ep_group=None):
        eligible = (isinstance(input_tensors, (list, tuple)) and input_tensors
                    and isinstance(norm_type, (int, float)) and norm_type == 2
                    and mpu is None and moe_ep_group is None and not use_graph)
        if eligible:
            is_tensor = torch.is_tensor
            device = (input_tensors[0].device
                      if is_tensor(input_tensors[0]) else None)
            eligible = device is not None and (
                device.type == "cpu"
                or (device.type == "cuda" and bool(cuda_allowed))
            )
            if eligible:
                allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
                eligible = all(
                    is_tensor(tensor) and tensor.device == device
                    and tensor.dtype in allowed_dtypes
                    and not getattr(tensor, "is_sparse", False)
                    and tensor.is_contiguous()
                    for tensor in input_tensors)
        if not eligible:
            return original(input_tensors, norm_type=norm_type, mpu=mpu,
                            use_graph=use_graph, moe_ep_group=moe_ep_group)
        if device.type == "cuda":
            total = _cuda_multi_tensor_l2_norm(
                torch, input_tensors, target_dtype=torch.float32)
            if total is None:
                return original(input_tensors, norm_type=norm_type, mpu=mpu,
                                use_graph=use_graph, moe_ep_group=moe_ep_group)
            module.mask_nan_or_inf_with_val_inplace(total, device=total.device)
            return total
        order = float(norm_type)
        terms = [tensor.detach().float().norm(order) ** order
                 for tensor in input_tensors]
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        total = total.pow(1. / order)
        module.mask_nan_or_inf_with_val_inplace(total, device=total.device)
        return total

    return global_norm


def make_get_weight_norm(module, original, *, cuda_allowed):
    """Compute DeepSpeed get_weight_norm in one CUDA multi-tensor L2 reduction."""
    torch = module.torch

    @wraps(original)
    def get_weight_norm(parameters, norm_type=2, mpu=None):
        if (not cuda_allowed or not isinstance(norm_type, (int, float))
                or float(norm_type) != 2.0):
            return original(parameters, norm_type=norm_type, mpu=mpu)
        is_tensor = torch.is_tensor
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        pipe_attr = module.PIPE_REPLICATED
        is_mp_param = module.is_model_parallel_parameter
        if is_tensor(parameters):
            param_list = [parameters]
        else:
            param_list = list(parameters)
        tensor_mp_rank = module.bwc_tensor_model_parallel_rank(mpu=mpu)
        selected = []
        device = None
        for p in param_list:
            if getattr(p, pipe_attr, False) and p.ds_pipe_replicated:
                continue
            if (tensor_mp_rank > 0) and not is_mp_param(p):
                continue
            if not is_tensor(p):
                return original(param_list, norm_type=norm_type, mpu=mpu)
            if device is None:
                if p.device.type != "cuda":
                    return original(param_list, norm_type=norm_type, mpu=mpu)
                device = p.device
            if p.device != device or p.dtype not in allowed_dtypes or p.is_sparse:
                return original(param_list, norm_type=norm_type, mpu=mpu)
            selected.append(p)
        if not selected:
            total = 0.0
            if mpu is not None:
                t = module.get_accelerator().FloatTensor([0.0])
                module.dist.all_reduce(
                    t, op=module.dist.ReduceOp.SUM, group=mpu.get_model_parallel_group())
                total = float(t[0].item()) ** 0.5
            return -1 if not math.isfinite(total) else total
        norm = _cuda_multi_tensor_l2_norm(torch, selected, target_dtype=torch.float32)
        if norm is None:
            return original(param_list, norm_type=norm_type, mpu=mpu)
        if mpu is not None:
            sq = (norm * norm).reshape((1,))
            module.dist.all_reduce(
                sq, op=module.dist.ReduceOp.SUM, group=mpu.get_model_parallel_group())
            val = float(sq[0].item()) ** 0.5
        else:
            val = float(norm.item())
        return -1 if not math.isfinite(val) else val

    return get_weight_norm


def make_clip_grad_norm(module, original, *, cuda_allowed):
    """Delegate confirmed single-rank dense CUDA clip_grad_norm_ to public torch.nn.utils."""
    torch = module.torch

    @wraps(original)
    def clip_grad_norm_(parameters, max_norm, norm_type=2, mpu=None):
        if (not cuda_allowed or mpu is not None
                or not isinstance(norm_type, (int, float))
                or float(norm_type) not in (1.0, 2.0, float("inf"))):
            return original(parameters, max_norm, norm_type=norm_type, mpu=mpu)
        groups = getattr(module, "groups", None)
        dist = getattr(module, "dist", None)
        is_init = getattr(dist, "is_initialized", None)
        get_dp = getattr(groups, "_get_data_parallel_group", None)
        get_ws = getattr(dist, "get_world_size", None)
        if (not callable(is_init) or not is_init()
                or not callable(get_dp) or not callable(get_ws)):
            return original(parameters, max_norm, norm_type=norm_type, mpu=mpu)
        pg = get_dp()
        if int(get_ws(group=pg)) != 1:
            return original(parameters, max_norm, norm_type=norm_type, mpu=mpu)
        utils_mod = getattr(getattr(torch, "nn", None), "utils", None)
        get_total_norm = getattr(utils_mod, "get_total_norm", None)
        clip_with_norm = getattr(utils_mod, "clip_grads_with_norm_", None)
        if not callable(get_total_norm) or not callable(clip_with_norm):
            return original(parameters, max_norm, norm_type=norm_type, mpu=mpu)
        is_tensor = torch.is_tensor
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        pipe_attr = getattr(module, "PIPE_REPLICATED", None)
        is_mp_param = getattr(module, "is_model_parallel_parameter", None)
        if is_tensor(parameters):
            param_list = [parameters]
        else:
            param_list = list(parameters)
        with_grads = []
        grads = []
        device = None
        for p in param_list:
            # Delegate pipeline-replicated or model-parallel params directly to upstream.
            if (pipe_attr is not None and getattr(p, pipe_attr, False)) or getattr(p, "ds_pipe_replicated", False):
                return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
            if callable(is_mp_param) and is_mp_param(p):
                return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
            g = getattr(p, "grad", None)
            if g is None:
                continue
            if not is_tensor(g):
                return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
            if g.numel() <= 0:
                return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
            if device is None:
                if g.device.type != "cuda":
                    return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
                device = g.device
            if g.device != device or g.dtype not in allowed_dtypes or g.is_sparse:
                return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
            with_grads.append(p)
            grads.append(g)
        if not with_grads:
            return original(param_list, max_norm, norm_type=norm_type, mpu=mpu)
        # Upstream computes total_norm in FP32 regardless of BF16/FP16 grad dtype.
        norm_inputs = list(grads)
        if all(g.dtype != torch.float32 for g in norm_inputs):
            norm_inputs.append(_zero_sentinel(torch, torch.float32, device))
        with torch.no_grad():
            total = get_total_norm(norm_inputs, norm_type=float(norm_type))
            if total.dtype != torch.float32:
                total = total.to(dtype=torch.float32)
            clip_with_norm(with_grads, float(max_norm), total)
        return total

    return clip_grad_norm_


def make_zero_grad_norm_direct(module, original, *, cuda_allowed):
    """Use multi-tensor CUDA L2 norm for ZeRO Stage 1/2 get_grad_norm_direct."""
    torch = module.torch

    @wraps(original)
    def get_grad_norm_direct(self, gradients, params, norm_type=2):
        if (not cuda_allowed or not isinstance(norm_type, (int, float))
                or float(norm_type) != 2.0):
            return original(self, gradients, params, norm_type=norm_type)
        is_tensor = torch.is_tensor
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        pipe_attr = module.PIPE_REPLICATED
        is_mp_param = module.is_model_parallel_parameter
        selected = []
        device = None
        mp_rank_zero = self.model_parallel_rank == 0
        param_gradients = (g for g in gradients if not getattr(g, "_zero_padding", False))
        for g, p in zip(param_gradients, params):
            if getattr(p, pipe_attr, False) and p.ds_pipe_replicated:
                continue
            if mp_rank_zero or is_mp_param(p):
                if not is_tensor(g):
                    return original(self, gradients, params, norm_type=norm_type)
                if device is None:
                    if g.device.type != "cuda":
                        return original(self, gradients, params, norm_type=norm_type)
                    device = g.device
                if g.device != device or g.dtype not in allowed_dtypes or g.is_sparse:
                    return original(self, gradients, params, norm_type=norm_type)
                selected.append(g)
        dp_ws = module.dist.get_world_size(group=self.dp_process_group)
        mp_ws = 1 if self.model_parallel_group is None else self.model_parallel_world_size
        if not selected:
            total_norm = torch.tensor(0.0, dtype=torch.float32, device=self.device)
            if dp_ws > 1:
                module.dist.all_reduce(
                    total_norm, op=module.dist.ReduceOp.SUM, group=self.dp_process_group)
            if mp_ws > 1:
                self._model_parallel_all_reduce(
                    tensor=total_norm, op=module.dist.ReduceOp.SUM)
            with torch.no_grad():
                return torch.where(
                    torch.isfinite(total_norm), total_norm,
                    _neg_one_sentinel(torch, total_norm.dtype, total_norm.device))
        norm_dtype = module.get_norm_dtype()
        acc_dtype = torch.float64 if norm_dtype == torch.float64 else torch.float32
        norm = _cuda_multi_tensor_l2_norm(torch, selected, target_dtype=acc_dtype)
        if norm is None:
            return original(self, gradients, params, norm_type=norm_type)
        with torch.no_grad():
            if dp_ws == 1 and mp_ws == 1:
                total_norm = norm if norm.dtype == torch.float32 else norm.float()
            else:
                sq = (norm * norm).float()
                if dp_ws > 1:
                    module.dist.all_reduce(
                        sq, op=module.dist.ReduceOp.SUM, group=self.dp_process_group)
                if mp_ws > 1:
                    self._model_parallel_all_reduce(tensor=sq, op=module.dist.ReduceOp.SUM)
                total_norm = sq.pow(0.5)
            return torch.where(
                torch.isfinite(total_norm), total_norm,
                _neg_one_sentinel(torch, total_norm.dtype, total_norm.device))

    return get_grad_norm_direct


def make_zero_scaled_global_norm(module, original, *, cuda_allowed):
    """Avoid stack + vector_norm when ZeRO Stage 1/2 has a single non-MoE group."""
    @wraps(original)
    def scaled_global_norm(self, norm_type=2):
        if (not cuda_allowed or norm_type != 2 or self.has_moe_layers
                or len(self.bit16_groups) != 1):
            return original(self, norm_type=norm_type)
        if self.cpu_offload:
            norm = self.complete_grad_norm_calculation_for_cpu_offload(self.params_in_partition[0])
        else:
            norm = self.get_grad_norm_direct(self.averaged_gradients[0], self.params_in_partition[0])
        return norm.abs()

    return scaled_global_norm


def make_zero_unscale_and_clip_grads(module, original, *, cuda_allowed):
    """Use public multi-tensor CUDA clip_grads_with_norm_ when loss_scale == 1.0."""
    torch = module.torch

    @wraps(original)
    def unscale_and_clip_grads(self, grad_groups_flat, total_norm):
        if self.clip_grad == 0.0 and self.loss_scale == 1.0:
            return
        if not cuda_allowed or self.loss_scale != 1.0 or self.clip_grad <= 0.0:
            return original(self, grad_groups_flat, total_norm)
        clip_fn = getattr(getattr(getattr(torch, "nn", None), "utils", None),
                          "clip_grads_with_norm_", None)
        if not callable(clip_fn):
            return original(self, grad_groups_flat, total_norm)
        is_tensor = torch.is_tensor
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        refs = []
        device = None
        for grad in grad_groups_flat:
            items = grad if isinstance(grad, list) else (grad,)
            for g in items:
                if not is_tensor(g) or g.is_sparse or g.dtype not in allowed_dtypes:
                    return original(self, grad_groups_flat, total_norm)
                if device is None:
                    if g.device.type != "cuda":
                        return original(self, grad_groups_flat, total_norm)
                    device = g.device
                if g.device != device:
                    return original(self, grad_groups_flat, total_norm)
                refs.append(_GradRef(g))
        if not refs:
            return
        norm_tensor = (total_norm if is_tensor(total_norm)
                       else torch.tensor(float(total_norm), dtype=torch.float32, device=device))
        clip_fn(refs, float(self.clip_grad), norm_tensor)

    return unscale_and_clip_grads
