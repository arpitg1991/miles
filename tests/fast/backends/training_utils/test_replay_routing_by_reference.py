"""R3 routing by reference (AGIMiles PR #179): the trainer hooks of ``--rollout-routing-lazy-loader-path``.

The rollout side leaves ``rollout_routed_experts`` None and puts each sample's routing file reference in its
``train_metadata``. The DP shards carry that metadata, ``prepare_rollout_data`` calls the loader, which gives
each sample a row-sliceable reference, and ``attach_replay_data`` reads on each rank only the rows that the rank
replays. These tests write int32 routing files as the gym does and check that every rank records the same int32
rows as the inline path, and that nothing changes without the loader.
"""

import argparse
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tests.fast.ray.rollout.conftest import make_args, make_sample

from miles.backends.training_utils import parallel
from miles.backends.training_utils.data.rollout import DataIterator, prepare_rollout_data
from miles.backends.training_utils.replay.data import attach_replay_data, register_replay_list_sequential
from miles.ray.rollout.train_data_conversion import (
    _package_shards,
    convert_samples_to_train_data,
    process_rollout_data_shard,
    split_train_data_by_dp_raw,
)
from miles.utils.args.configs.algo import AlgoConfig
from miles.utils.function_registry import function_registry
from miles.utils.replay_base import BaseReplayManager, Replay

L, K = 4, 3  # MoE layers (replay streams) and top-k; Ergo has 64 and 8
LOADER = "tests.fast.routing_by_reference.loader"
PLUGIN_LOADER = "amzn_agi_miles.arena.nats_arena.routing_replay.lazy_routing_from_metadata"


# ---------------------------------------------------------------- fixtures


def _routing(rows: int, seed: int) -> np.ndarray:
    """int32 routing as SGLang returns it: expert ids 0..255 (Ergo has 256 experts)."""
    return np.random.default_rng(seed).integers(0, 256, size=(rows, L, K), dtype=np.int32)


def _write(tmp_path: Path, name: str, arr: np.ndarray) -> dict:
    """The gym's ``routed_experts_ref``: a raw little-endian int32 ``.routing`` file."""
    blob = arr.astype("<i4").tobytes()
    path = tmp_path / f"{name}.routing"
    path.write_bytes(blob)
    return {"path": str(path), "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


class _FileRouting:
    """A row-sliceable reference to an int32 routing file, as the plugin's ``LazyRouting``: int16 rows, one read
    per slice. ``reads`` records the row ranges read."""

    def __init__(self, path: str, rows: int) -> None:
        self.path, self.shape, self.dtype = path, (rows, L, K), torch.int16
        self.reads: list[tuple[int, int]] = []

    def __getitem__(self, item: slice) -> torch.Tensor:
        start, stop, step = item.indices(self.shape[0])
        assert step == 1 and stop > start
        self.reads.append((start, stop))
        per_row = L * K * 4
        with open(self.path, "rb") as fh:
            fh.seek(start * per_row)
            raw = fh.read((stop - start) * per_row)
        return torch.from_numpy(np.frombuffer(raw, dtype="<i4").reshape(-1, L, K).astype(np.int16))


class _Replay:
    def __init__(self, stream_idx=None):
        self.stream_idx = stream_idx
        self.recorded = []

    def record(self, value):
        self.recorded.append(value)

    def clear(self):
        self.recorded = []


def _manager(streams: list[int] | None = None) -> BaseReplayManager:
    """The routing replay manager's settings: rollout_routed_experts, split by sequence parallelism.

    `streams` are the layers this rank registers (a pipeline stage's, as assign_routed_experts_streams sets them).
    """
    manager = BaseReplayManager()
    manager.data_key = "rollout_routed_experts"
    manager.replays = [_Replay() for _ in range(L)] if streams is None else [_Replay(s) for s in streams]
    manager.register_replay_list_func = register_replay_list_sequential
    manager.if_sp_region = True
    return manager


def _set_parallel_state(monkeypatch, *, cp_size=1, cp_rank=0, tp_size=1, tp_rank=0):
    state = SimpleNamespace(
        cp=SimpleNamespace(size=cp_size, rank=cp_rank),
        tp=SimpleNamespace(size=tp_size, rank=tp_rank),
        effective_dp=SimpleNamespace(rank=0, size=1),
    )
    monkeypatch.setattr(parallel, "_parallel_state", state)


def _train_args(*, loader, sequence_parallel=False, allgather_cp=False, data_pad_size_multiplier=1, **overrides):
    """The trainer config fields that prepare_rollout_data and attach_replay_data read (Megatron ones under backend)."""
    fields = dict(
        enable_witness=False,
        multimodal_token_space_processing=False,
        qkv_format="thd",
        use_rollout_routing_replay=True,
        rollout_routing_lazy_loader_path=loader,
        allgather_cp=allgather_cp,
        train_backend="megatron",
        backend=SimpleNamespace(sequence_parallel=sequence_parallel, num_layers=L, moe_router_topk=K),
        data_pad_size_multiplier=data_pad_size_multiplier,
        save_debug_train_data=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _fill(manager, args, rollout_data, micro_batches, blocks=None):
    """attach_replay_data over the micro batch schedule, waited for; returns each stream's recorded entries."""
    attach_replay_data(
        manager,
        args=args,
        data_iterator=[DataIterator(rollout_data, micro_batch_indices=micro_batches)],
        num_microbatches=[len(micro_batches)],
        rollout_data=rollout_data,
        sequence_first=True,
        blocks=blocks,
    )
    manager.wait_filled(len(micro_batches) - 1)
    return [list(replay.recorded) for replay in manager.replays]


def _assert_same_entries(lazy, eager):
    assert len(lazy) == len(eager)
    for lazy_stream, eager_stream in zip(lazy, eager, strict=True):
        assert len(lazy_stream) == len(eager_stream) > 0
        for a, b in zip(lazy_stream, eager_stream, strict=True):
            assert a.dtype == b.dtype == torch.int32
            assert torch.equal(a, b)


# ---------------------------------------------------------------- utils/args/configs/algo.py


def test_the_loader_flag_is_a_typed_algo_field_off_by_default():
    assert AlgoConfig.model_fields["rollout_routing_lazy_loader_path"].default is None
    parser = argparse.ArgumentParser()
    AlgoConfig.add_arguments(parser)
    assert parser.parse_args([]).rollout_routing_lazy_loader_path is None
    assert parser.parse_args(["--rollout-routing-lazy-loader-path", LOADER]).rollout_routing_lazy_loader_path == LOADER


# ---------------------------------------------------------------- ray/rollout/train_data_conversion.py


def _convert(args, samples):
    return convert_samples_to_train_data(
        args,
        samples,
        metadata={},
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=None,
    )


def _ref_samples(n=2):
    return [make_sample(index=i, train_metadata={"routing_ref": {"pad": True, "rows": 3}}) for i in range(n)]


def test_samples_without_inline_routing_pass_the_conversion_under_the_loader():
    args = make_args(
        rewards_normalization=False, use_rollout_routing_replay=True, rollout_routing_lazy_loader_path=LOADER
    )
    train_data = _convert(args, _ref_samples())
    assert "rollout_routed_experts" not in train_data
    assert train_data["metadata"] == [s.train_metadata for s in _ref_samples()]


def test_without_the_loader_the_r3_fail_fast_stays():
    args = make_args(
        rewards_normalization=False, use_rollout_routing_replay=True, rollout_routing_lazy_loader_path=None
    )
    with pytest.raises(ValueError, match="carry no rollout_routed_experts"):
        _convert(args, _ref_samples())


def _shards(loader):
    data = {"tokens": [[i] for i in range(4)], "metadata": [{"routing_ref": i} for i in range(4)]}
    return _package_shards(
        SimpleNamespace(multi_lora_n_adapters=0, rollout_routing_lazy_loader_path=loader), data, [[0, 2], [1, 3]]
    )


def test_each_dp_shard_carries_its_samples_metadata_under_the_loader():
    assert [shard["metadata"] for shard in _shards(LOADER)] == [
        [{"routing_ref": 0}, {"routing_ref": 2}],
        [{"routing_ref": 1}, {"routing_ref": 3}],
    ]


def test_without_the_loader_the_dp_shards_keep_their_keys():
    assert all("metadata" not in shard for shard in _shards(None))


# ---------------------------------------------------------------- backends/training_utils/data/rollout.py


def _shard(**extra):
    return {"tokens": [[1, 2, 3], [4, 5]], "loss_masks": [[1, 1], [1]], "metadata": [{"r": 0}, {"r": 1}], **extra}


def test_prepare_rollout_data_puts_the_loader_result_where_the_fill_reads_routing(monkeypatch):
    _set_parallel_state(monkeypatch)
    calls, proxies = [], [object(), object()]

    def loader(args, rollout_data):
        calls.append(rollout_data["metadata"])
        return proxies

    with function_registry.temporary(LOADER, loader):
        out = prepare_rollout_data(_train_args(loader=LOADER), _shard(), sample_device=torch.device("cpu"))
    assert calls == [[{"r": 0}, {"r": 1}]]
    assert out["rollout_routed_experts"] is proxies


def test_a_loader_that_finds_no_reference_leaves_the_shard_as_it_is(monkeypatch):
    _set_parallel_state(monkeypatch)
    with function_registry.temporary(LOADER, lambda args, rollout_data: None):
        out = prepare_rollout_data(_train_args(loader=LOADER), _shard(), sample_device=torch.device("cpu"))
    assert "rollout_routed_experts" not in out


@pytest.mark.parametrize(
    "loader,use_rollout_routing_replay,inline",
    [(None, True, False), (None, True, True), (LOADER, False, False), (LOADER, True, True)],
    ids=["no-loader", "no-loader-inline", "no-r3", "inline-routing"],
)
def test_prepare_rollout_data_keeps_its_path_unless_the_loader_has_work(
    monkeypatch, loader, use_rollout_routing_replay, inline
):
    """Without the loader, without R3, or with inline routing, the loader is not called and the routing is as before."""
    _set_parallel_state(monkeypatch)
    arrays = [_routing(2, 0), _routing(1, 1)]
    shard = _shard(rollout_routed_experts=arrays) if inline else _shard()

    def loader_fn(args, rollout_data):
        raise AssertionError("the loader must not run here")

    with function_registry.temporary(LOADER, loader_fn):
        out = prepare_rollout_data(
            _train_args(loader=loader, use_rollout_routing_replay=use_rollout_routing_replay),
            shard,
            sample_device=torch.device("cpu"),
        )
    if inline:
        for got, want in zip(out["rollout_routed_experts"], arrays, strict=True):
            assert isinstance(got, torch.Tensor) and got.dtype == torch.int32 and np.array_equal(got.numpy(), want)
    else:
        assert "rollout_routed_experts" not in out


# ---------------------------------------------------------------- backends/training_utils/replay/data.py

# Token counts: rows are one fewer; with padding to multiples of 1, 3 and 4 and two CP sizes these cover
# samples that span TP slices, slices that hold only padding, and zigzag chunks past a sample's end.
LENGTHS = [7, 13, 5, 2, 21, 9]
MICRO_BATCHES = [[0, 1], [2], [3, 4, 5]]


def _batches(tmp_path, lengths=LENGTHS):
    arrays = [_routing(n - 1, seed=i) for i, n in enumerate(lengths)]
    refs = [_write(tmp_path, f"s{i}", a) for i, a in enumerate(arrays)]
    tokens = [torch.arange(n) for n in lengths]
    eager = {"rollout_routed_experts": [torch.from_numpy(a) for a in arrays], "tokens": tokens, "max_seq_lens": None}
    lazy_refs = [_FileRouting(r["path"], len(a)) for r, a in zip(refs, arrays, strict=True)]
    lazy = {"rollout_routed_experts": list(lazy_refs), "tokens": tokens, "max_seq_lens": None}
    return eager, lazy, lazy_refs


@pytest.mark.parametrize("data_pad_size_multiplier", [1, 3])
@pytest.mark.parametrize(
    "cp_size,allgather_cp", [(1, False), (2, False), (2, True)], ids=["cp1", "zigzag", "allgather"]
)
@pytest.mark.parametrize("tp_size,sequence_parallel", [(1, False), (2, False), (2, True), (4, True)])
@pytest.mark.parametrize("blocks", [None, [(1, 3)]], ids=["all-streams", "pp-stage"])
def test_every_rank_records_the_inline_rows_from_the_references(
    monkeypatch, tmp_path, data_pad_size_multiplier, cp_size, allgather_cp, tp_size, sequence_parallel, blocks
):
    args = _train_args(
        loader=LOADER,
        sequence_parallel=sequence_parallel,
        allgather_cp=allgather_cp,
        data_pad_size_multiplier=data_pad_size_multiplier,
    )
    streams = None if blocks is None else [s for start, end in blocks for s in range(start, end)]
    for cp_rank in range(cp_size):
        for tp_rank in range(tp_size):
            _set_parallel_state(monkeypatch, cp_size=cp_size, cp_rank=cp_rank, tp_size=tp_size, tp_rank=tp_rank)
            eager, lazy, refs = _batches(tmp_path)
            want = _fill(_manager(streams), args, eager, MICRO_BATCHES, blocks)
            got = _fill(_manager(streams), args, lazy, MICRO_BATCHES, blocks)
            _assert_same_entries(got, want)
            read = sum(stop - start for r in refs for start, stop in r.reads)
            total = sum(n - 1 for n in LENGTHS)
            if sequence_parallel and cp_size == 1:
                # Only this rank's sequence-parallel part is read, not every row of its samples.
                assert read < total
            assert read <= total


def test_the_recorded_rows_index_the_router_scores(monkeypatch, tmp_path):
    """The replayed ids reach ``scores.gather`` in ``get_topk_fn``, which takes no int16 index (the reference's dtype)."""
    _set_parallel_state(monkeypatch)
    _, lazy, refs = _batches(tmp_path)
    [entries, *_] = _fill(_manager(), _train_args(loader=LOADER), lazy, MICRO_BATCHES)
    ids = entries[0]
    with pytest.raises(RuntimeError, match="int32/int64"):
        torch.zeros(ids.shape[0], 256).gather(1, ids.to(refs[0].dtype))

    manager = BaseReplayManager()
    manager.enabled, manager.stage = True, "replay_forward"
    manager.enable_check_replay_result = False
    replay = Replay()
    replay.staged_forward_ids = ids
    manager.set_current(replay)
    scores = torch.rand(ids.shape[0], 256)
    probs, top = manager.get_topk_fn(lambda *a, **kw: None, return_probs=True)(scores, K)
    real = (ids != -1).all(dim=-1)
    assert torch.equal(top[real], ids[real].to(top.dtype)) and torch.equal(probs, scores.gather(1, top))


# ---------------------------------------------------------------- end to end, with the arena plugin's loader


@pytest.mark.parametrize("with_schedule", [False, True], ids=["train-side-schedule", "rollout-side-schedule"])
@pytest.mark.parametrize("tp_size", [1, 4])
def test_end_to_end_with_the_arena_plugin(monkeypatch, tmp_path, with_schedule, tp_size):
    """Gym files -> stash_lazy_routing -> convert -> DP shards -> prepare_rollout_data (the plugin's loader) -> fill,
    against the inline routing that materialize_group_routing would decode, on every DP shard and TP rank."""
    rr = pytest.importorskip("amzn_agi_miles.arena.nats_arena.routing_replay")
    monkeypatch.delenv(rr.ROUTING_DIR_ENV, raising=False)
    lengths = [11, 6, 17, 4, 9, 14]
    samples = []
    for i, n in enumerate(lengths):
        # SGLang may append the stop-edge row; sample 2 carries it.
        arr = _routing(n - 1 + (i == 2), seed=10 + i)
        s = make_sample(index=i, group_index=i // 2, response_length=n)
        s.metadata = {"task_id": f"t{i}", rr.REF_KEY: _write(tmp_path, f"g-{i}", arr)}
        samples.append(s)

    eager_samples = copy.deepcopy(samples)
    for s in eager_samples:
        raw = Path(s.metadata.pop(rr.REF_KEY)["path"]).read_bytes()
        s.rollout_routed_experts = rr.decode_routing(raw, num_tokens=len(s.tokens), num_layers=L, topk=K)
    rollout_args = make_args(
        rewards_normalization=False,
        use_rollout_routing_replay=True,
        rollout_routing_lazy_loader_path=PLUGIN_LOADER,
        num_layers=L,
        moe_router_topk=K,
    )
    paths = rr.stash_lazy_routing(samples, rollout_args)
    assert len(paths) == len(lengths) and all(s.rollout_routed_experts is None for s in samples)

    def shards(args, group):
        data = _convert(args, group)
        out = [process_rollout_data_shard(args, shard) for shard in split_train_data_by_dp_raw(args, data, dp_size=2)]
        for shard in out:
            if with_schedule:  # the rollout-side DP schedule ships each shard's micro batches
                shard["micro_batch_indices"] = [[0, 1], [2]]
        return out

    lazy_shards = shards(rollout_args, samples)
    eager_shards = shards(make_args(rewards_normalization=False, use_rollout_routing_replay=True), eager_samples)
    for lazy_shard, eager_shard in zip(lazy_shards, eager_shards, strict=True):
        assert "metadata" in lazy_shard and "metadata" not in eager_shard
        for tp_rank in range(tp_size):
            _set_parallel_state(monkeypatch, tp_size=tp_size, tp_rank=tp_rank)
            args = _train_args(loader=PLUGIN_LOADER, sequence_parallel=tp_size > 1, data_pad_size_multiplier=2)
            lazy = prepare_rollout_data(args, copy.deepcopy(lazy_shard), sample_device=torch.device("cpu"))
            eager = prepare_rollout_data(args, copy.deepcopy(eager_shard), sample_device=torch.device("cpu"))
            assert all(isinstance(r, rr.LazyRouting) for r in lazy["rollout_routed_experts"])
            micro_batches = [[0, 1], [2]]
            _assert_same_entries(
                _fill(_manager(), args, lazy, micro_batches), _fill(_manager(), args, eager, micro_batches)
            )
    assert all(Path(p).exists() for p in paths), "the train side reads the files and leaves them to the reaper"
