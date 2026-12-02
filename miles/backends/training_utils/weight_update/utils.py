from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256


def record_lora_checksums(bucket, checksums) -> None:
    """Accumulate the sha256 checksums the engines verify at end_weight_update.

    A LoRA tensor is named ``<adapter>:<hf key>``. Base tensors share the buckets, and a base name may hold a ``:`` of
    its own (Ergo's released expert slabs, ``layers.1.feed_forward.up_proj[0:1]``), so only a prefix that names one of
    the adapters in ``checksums`` marks a LoRA tensor.
    """
    for name, tensor in bucket:
        lora_name, sep, hf_key = name.partition(":")
        if not sep or lora_name not in checksums:
            continue
        checksums[lora_name][hf_key] = hash_tensor_sha256(tensor)
