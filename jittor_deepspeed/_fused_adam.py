"""Tensor implementations of DeepSpeed's private Adam extension bindings."""
from types import SimpleNamespace


def cuda_fused_adam_builder(original_builder):
    class Builder(original_builder):
        def load(self, *args, **kwargs):
            from deepspeed.accelerator import get_accelerator
            if get_accelerator().device_name() not in ("cuda", "npu"):
                return super().load(*args, **kwargs)
            return SimpleNamespace(multi_tensor_adam=_multi_tensor_adam)
    return Builder


class _CPUAdamBinding:
    def __init__(self):
        self._adamw_modes = {}
        self._zenflow_handles = {}
        self._next_zenflow_handle = 0

    def create_adam(self, optimizer_id, lr, beta1, beta2, eps, weight_decay,
                    adamw_mode, should_log):
        self._adamw_modes[optimizer_id] = bool(adamw_mode)

    def destroy_adam(self, optimizer_id):
        self._adamw_modes.pop(optimizer_id, None)

    def adam_update(self, optimizer_id, step, lr, beta1, beta2, eps,
                    weight_decay, bias_correction, parameter, gradient,
                    first_moment, second_moment):
        _adam_update(
            parameter, gradient, first_moment, second_moment,
            lr=lr, beta1=beta1, beta2=beta2, eps=eps, step=step,
            weight_decay=weight_decay,
            adamw_mode=self._adamw_modes[optimizer_id],
            bias_correction=bias_correction)

    def adam_rollback(self, *args, **kwargs):
        raise NotImplementedError("Jittor CPUAdam does not support optimizer rollback")

    def zenflow_adam_create(self, optimizer_id, affinity):
        handle = self._next_zenflow_handle
        self._next_zenflow_handle += 1
        self._zenflow_handles[handle] = {
            "optimizer_id": optimizer_id,
            "groups": [],
        }
        return handle

    def zenflow_adam_register_group(
            self, handle, parameter, grad0, grad1, exp_avg0, exp_avg1,
            exp_avg_sq0, exp_avg_sq1, stale):
        self._zenflow_handles[handle]["groups"].append({
            "parameter": parameter,
            "gradients": (grad0, grad1),
            "first_moments": (exp_avg0, exp_avg1),
            "second_moments": (exp_avg_sq0, exp_avg_sq1),
            "stale": stale,
        })

    def zenflow_adam_destroy(self, handle):
        self._zenflow_handles.pop(handle, None)

    @staticmethod
    def zenflow_adam_ctrl_size():
        # The synchronous fallback ignores the native semaphore control block,
        # but DeepSpeed still allocates a byte tensor and passes its data_ptr.
        return 1

    @staticmethod
    def zenflow_adam_ctrl_init(control_ptr, num_groups):
        return None

    def zenflow_adam_submit(
            self, control_ptr, now_state, step, learning_rates, beta1s,
            beta2s, epsilons, weight_decays, bias_corrections):
        if len(self._zenflow_handles) != 1:
            raise RuntimeError("Jittor ZenFlow expects one active optimizer")
        record = next(iter(self._zenflow_handles.values()))
        groups = record["groups"]
        if len(groups) != len(learning_rates):
            raise RuntimeError("Jittor ZenFlow optimizer group count changed")
        adamw_mode = self._adamw_modes[record["optimizer_id"]]
        for index, group in enumerate(groups):
            _adam_update(
                group["parameter"], group["gradients"][now_state],
                group["first_moments"][now_state],
                group["second_moments"][now_state],
                lr=learning_rates[index], beta1=beta1s[index],
                beta2=beta2s[index], eps=epsilons[index], step=step,
                weight_decay=weight_decays[index], adamw_mode=adamw_mode,
                bias_correction=bool(bias_corrections[index]))
            _write_tensor(group["stale"], group["parameter"])

    @staticmethod
    def zenflow_adam_wait(control_ptr, timeout_s):
        return True

    @staticmethod
    def zenflow_adam_ctrl_exit(control_ptr):
        return None


def start_zenflow_optimizer_synchronously(zf_optimizer):
    """Run ZenFlow's CPU Adam update in-process when native extensions are absent.

    The upstream overlap path normally spawns a worker backed by a native
    semaphore control block. Jittor's tensor implementation already provides
    the Adam math, so retain the double-buffer and stale-weight semantics while
    executing the small fallback update synchronously.
    """
    import torch

    op = _CPUAdamBinding()
    op.create_adam(0, 1e-3, 0.9, 0.999, 1e-8, 0.0, True, False)
    handle = op.zenflow_adam_create(0, [])
    if zf_optimizer.zf_stage3:
        parameters = list(zf_optimizer.fp32_partitioned_groups_flat)
    else:
        parameters = [group["params"][0]
                      for group in zf_optimizer.optimizer.param_groups]
    for parameter in parameters:
        if not hasattr(parameter, "stale_param"):
            parameter.stale_param = torch.zeros_like(
                parameter.data, dtype=parameter.dtype, device=parameter.device)
        exp_avg0 = torch.zeros_like(parameter)
        exp_avg1 = torch.zeros_like(parameter)
        exp_avg_sq0 = torch.zeros_like(parameter)
        exp_avg_sq1 = torch.zeros_like(parameter)
        op.zenflow_adam_register_group(
            handle, parameter.data, parameter.overlap_grad[0].data,
            parameter.overlap_grad[1].data, exp_avg0, exp_avg1,
            exp_avg_sq0, exp_avg_sq1, parameter.stale_param.data)
    control = torch.zeros(op.zenflow_adam_ctrl_size(), dtype=torch.uint8)
    op.zenflow_adam_ctrl_init(control.data_ptr(), len(parameters))
    zf_optimizer.zf_op = op
    zf_optimizer.zf_ctrl = control
    zf_optimizer.process_optimizer_established = True


def cpu_adam_builder(original_builder):
    class Builder(original_builder):
        def load(self, *args, **kwargs):
            return _CPUAdamBinding()
    return Builder


def _multi_tensor_adam(chunk_size, overflow_buffer, tensor_lists, lr, beta1,
                       beta2, eps, step, adam_w_mode, bias_correction, decay):
    import jittor as jt
    import torch
    gradients, parameters, first_moments, second_moments = tensor_lists
    with torch.no_grad():
        for grad, param, first, second in zip(
                gradients, parameters, first_moments, second_moments, strict=True):
            _adam_update(
                param, grad, first, second, lr=lr, beta1=beta1,
                beta2=beta2, eps=eps, step=step, weight_decay=decay,
                adamw_mode=adam_w_mode, bias_correction=bias_correction,
                sync=False)
    jt.sync_all()


def _adam_update(parameter, gradient, first_moment, second_moment, *, lr,
                 beta1, beta2, eps, step, weight_decay, adamw_mode,
                 bias_correction, sync=True):
    # Both DeepSpeed Adam extensions compute in FP32 and cast only their stores.
    weight = parameter.float()
    grad = gradient.float()
    if not adamw_mode and weight_decay:
        grad = grad + weight * weight_decay
    first = first_moment.float() * beta1 + grad * (1.0 - beta1)
    second = second_moment.float() * beta2 + (grad * grad) * (1.0 - beta2)
    correction1 = 1.0 - beta1 ** step if bias_correction else 1.0
    correction2 = 1.0 - beta2 ** step if bias_correction else 1.0
    update = (first / correction1) / ((second / correction2).sqrt() + eps)
    if adamw_mode and weight_decay:
        update = update + weight * weight_decay
    _write_tensors((
        (parameter, weight - lr * update),
        (first_moment, first),
        (second_moment, second),
    ), sync=sync)


def _write_tensor(target, value):
    """Store an FP32 Adam result without replacing low-precision storage."""
    _write_tensors(((target, value),))


def _write_tensors(pairs, *, sync=True):
    """Store one Adam update, including native Vars without Torch methods."""
    # ``_update`` is a graph/storage rebind in Jittor, so writing an FP32
    # computation through it changes a BF16 parameter into FP32.  ``copy_``
    # has the required Torch semantics: cast to the destination dtype while
    # retaining the destination allocation and its detached aliases.
    native = []
    copied = False
    for target, value in pairs:
        copy = getattr(target, "copy_", None)
        if copy is not None:
            copy(value)
            copied = True
            continue
        # DeepSpeed can hand the fallback the underlying ``jittor.Var``
        # instead of the Torch facade. Native Vars intentionally do not expose
        # ``copy_``; use their imperative storage copy, never ``_update``.
        if str(value.dtype) != str(target.dtype):
            value = value.cast(target.dtype)
        native.append((target, value))
    import jittor as jt
    if not native:
        # Torch executes optimizer stores eagerly.  Jittor's copy_ preserves
        # the destination allocation but may otherwise leave the write in the
        # lazy graph, which lets several ZenFlow steps retain aliases to old
        # optimizer buffers.  Finish the store before those buffers are reused.
        if copied and sync:
            jt.sync_all()
        return

    # Every RHS reads the pre-update parameter/moment storages. Materialize
    # the whole Adam group once before changing any of those bytes.
    jt.sync_all()
    with jt.no_grad():
        for target, value in native:
            target._copy_into(value)
    jt.sync_all()
