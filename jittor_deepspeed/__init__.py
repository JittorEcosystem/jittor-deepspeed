"""Optional, source-pinned DeepSpeed eager-training integration."""

def arm(*args, **kwargs):
    from .bootstrap import arm as activate
    return activate(*args, **kwargs)

def register(register_module_patch):
    from jittor.compat.transaction import active_transaction
    arm(transaction=active_transaction())

__all__ = ["arm", "register"]
