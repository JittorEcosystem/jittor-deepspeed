"""CUDA tensor implementation of DeepSpeed's private multi_tensor_adam binding."""
from types import SimpleNamespace


def cuda_fused_adam_builder(original_builder):
    class Builder(original_builder):
        def load(self, *args, **kwargs):
            from deepspeed.accelerator import get_accelerator
            if get_accelerator().device_name() != "cuda":
                return super().load(*args, **kwargs)
            return SimpleNamespace(multi_tensor_adam=_multi_tensor_adam)
    return Builder


def _multi_tensor_adam(chunk_size, overflow_buffer, tensor_lists, lr, beta1,
                       beta2, eps, step, adam_w_mode, bias_correction, decay):
    import torch
    gradients, parameters, first_moments, second_moments = tensor_lists
    correction1 = 1.0 - beta1 ** step if bias_correction else 1.0
    correction2 = 1.0 - beta2 ** step if bias_correction else 1.0
    with torch.no_grad():
        for grad, param, first, second in zip(
                gradients, parameters, first_moments, second_moments, strict=True):
            # The CUDA kernel computes in FP32 and casts only its three stores.
            weight = param.float()
            g = grad.float()
            if not adam_w_mode and decay:
                g = g + weight * decay
            m = first.float() * beta1 + g * (1.0 - beta1)
            v = second.float() * beta2 + (g * g) * (1.0 - beta2)
            update = (m / correction1) / ((v / correction2).sqrt() + eps)
            if adam_w_mode and decay:
                update = update + weight * decay
            param.copy_(weight - lr * update)
            first.copy_(m)
            second.copy_(v)
