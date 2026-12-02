"""--check-lora-weight-equal records a checksum per adapter tensor; base tensors in the same bucket are skipped, even
when their names contain ':' (Ergo's released expert slabs)."""

import torch

from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256
from miles.backends.training_utils.weight_update.utils import record_lora_checksums


def test_only_adapter_tensors_are_recorded_and_slab_names_are_base_weights():
    adapter = torch.arange(6, dtype=torch.float32).view(2, 3)
    bucket = [
        ("miles_lora:model.layers.1.attention.wqkv.lora_A.weight", adapter),
        ("layers.1.feed_forward.up_proj[0:1]", torch.ones(1, 4, 2)),
        ("layers.1.attention.wo.weight", torch.zeros(2, 2)),
    ]
    checksums = {"miles_lora": {}}

    record_lora_checksums(bucket, checksums)

    assert checksums == {"miles_lora": {"model.layers.1.attention.wqkv.lora_A.weight": hash_tensor_sha256(adapter)}}
