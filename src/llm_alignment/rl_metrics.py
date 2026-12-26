"""Explicit tensor-payload accounting, not peak process or device memory."""
from .sft import payload


def tensor_bytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def rl_payload(trainable, optimizer, reference, rollout, reward=None):
    result=payload(trainable,optimizer)
    result["reference_parameter_bytes"]=tensor_bytes(reference.parameters())
    result["rollout_tensor_bytes"]=tensor_bytes(rollout)
    result["reward_parameter_bytes"]=tensor_bytes(reward.parameters()) if reward is not None else 0
    result["counted_bytes"]=sum(result.values())
    return result
