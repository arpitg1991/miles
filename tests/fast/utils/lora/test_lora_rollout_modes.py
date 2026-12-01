"""What the rollout engines get from a LoRA run: the served adapter, its merge into the base, or the frozen base."""

from argparse import Namespace

import pytest

from miles.utils.lora.arguments import _validate_lora_merge_for_rollout, validate_lora_args
from miles.utils.lora.utils import lora_merge_for_rollout, lora_rollout_enabled, lora_sync_reads_adapter


@pytest.mark.parametrize(
    "flags, served, merged",
    [
        (dict(lora_rank=0), False, False),
        (dict(lora_rank=0, lora_merge_for_rollout=True), False, False),
        (dict(lora_rank=8), True, False),
        (dict(lora_rank=8, lora_train_only=True), False, False),
        (dict(lora_rank=8, lora_merge_for_rollout=True), False, True),
    ],
    ids=["full-model", "full-model-ignores-merge", "served", "train-only", "merged"],
)
def test_rollout_modes(flags, served, merged):
    args = Namespace(**(dict(lora_adapter_path=None, lora_train_only=False, lora_merge_for_rollout=False) | flags))
    assert lora_rollout_enabled(args) == served
    assert lora_merge_for_rollout(args) == merged
    # the weight sync reads the adapter unless the engines keep the frozen base
    assert lora_sync_reads_adapter(args) == (served or merged)


def _merge_args(**overrides):
    defaults = dict(
        train_backend="megatron",
        lora_merge_for_rollout=True,
        megatron_to_hf_mode="raw",
        multi_lora=False,
        lora_train_only=False,
        lora_base_cpu_backup=False,
        check_lora_weight_equal=False,
    )
    return Namespace(**(defaults | overrides))


def test_merge_for_rollout_accepts_one_native_adapter():
    _validate_lora_merge_for_rollout(_merge_args())


@pytest.mark.parametrize(
    "override, message",
    [
        (dict(train_backend="torchtitan"), "not implemented for --train-backend torchtitan"),
        (dict(megatron_to_hf_mode="bridge"), "--megatron-to-hf-mode raw"),
        (dict(multi_lora=True), "no multi-LoRA"),
        (dict(lora_train_only=True), "--lora-train-only"),
        (dict(lora_base_cpu_backup=True), "--lora-base-cpu-backup"),
        (dict(check_lora_weight_equal=True), "--check-weight-update-equal"),
    ],
)
def test_merge_for_rollout_rejects_conflicting_modes(override, message):
    with pytest.raises(AssertionError, match=message):
        _validate_lora_merge_for_rollout(_merge_args(**override))


def test_merge_for_rollout_without_lora_is_refused():
    """Without an adapter the flag would merge nothing: a silent no-op, so validation refuses it."""
    args = Namespace(
        lora_type="lora",
        lora_adapter_convert_save=None,
        lora_adapter_path=None,
        lora_rank=0,
        lora_merge_for_rollout=True,
        multi_lora_n_adapters=0,
    )
    with pytest.raises(AssertionError, match="needs LoRA"):
        validate_lora_args(args)
