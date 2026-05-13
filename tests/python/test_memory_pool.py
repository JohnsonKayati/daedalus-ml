import gc

import pytest
import daedalus


_UNLIMITED_CACHE = (1 << 64) - 1


def _reset_pool(enabled=True):
    gc.collect()
    daedalus._memory_pool_set_enabled(True)
    daedalus._memory_pool_set_max_cached_bytes(_UNLIMITED_CACHE)
    daedalus._memory_pool_clear_cache()
    daedalus._memory_pool_reset_scratch("cpu")
    daedalus._memory_pool_reset_stats()
    daedalus._memory_pool_set_enabled(enabled)


def teardown_function(_):
    _reset_pool(True)


def test_cpu_repeated_tensor_allocations_reuse_memory():
    _reset_pool(True)

    t = daedalus.zeros([1024])
    del t
    gc.collect()

    t = daedalus.zeros([1024])
    del t
    gc.collect()

    stats = daedalus._memory_pool_stats()
    assert stats["total_allocations"] >= 2
    assert stats["raw_allocations"] == 1
    assert stats["reused_allocations"] >= 1


def test_cpu_near_size_allocations_reuse_same_bin():
    _reset_pool(True)

    t = daedalus.zeros([257])  # 1028 bytes -> 1088-byte bin.
    del t
    gc.collect()

    t = daedalus.zeros([258])  # 1032 bytes -> same 1088-byte bin.
    del t
    gc.collect()

    stats = daedalus._memory_pool_stats()
    assert stats["total_allocations"] == 2
    assert stats["raw_allocations"] == 1
    assert stats["reused_allocations"] == 1
    assert stats["current_bytes"] == 0


def test_memory_pool_evicts_cached_blocks_over_limit():
    _reset_pool(True)
    daedalus._memory_pool_set_max_cached_bytes(4096)

    tensors = [daedalus.zeros([1024]) for _ in range(3)]
    del tensors
    gc.collect()

    stats = daedalus._memory_pool_stats()
    assert daedalus._memory_pool_max_cached_bytes() == 4096
    assert stats["current_bytes"] == 0
    assert stats["cached_bytes"] <= 4096
    assert stats["cached_bytes"] == 4096


def test_memory_pool_lowering_limit_evicts_existing_cache():
    _reset_pool(True)

    tensors = [daedalus.zeros([1024]) for _ in range(2)]
    del tensors
    gc.collect()
    assert daedalus._memory_pool_stats()["cached_bytes"] == 8192

    daedalus._memory_pool_set_max_cached_bytes(4096)

    stats = daedalus._memory_pool_stats()
    assert daedalus._memory_pool_max_cached_bytes() == 4096
    assert stats["current_bytes"] == 0
    assert stats["cached_bytes"] == 4096


def test_cpu_scratch_allocator_uses_bump_pointer_and_reset():
    _reset_pool(True)

    first = daedalus._memory_pool_scratch_allocate(100)
    second = daedalus._memory_pool_scratch_allocate(200)
    stats = daedalus._memory_pool_scratch_stats("cpu")

    assert first != 0
    assert second == first + 128
    assert stats["reserved_bytes"] >= 1024 * 1024
    assert stats["used_bytes"] == 384
    assert stats["peak_used_bytes"] >= 384

    daedalus._memory_pool_reset_scratch("cpu")
    third = daedalus._memory_pool_scratch_allocate(64)
    stats = daedalus._memory_pool_scratch_stats("cpu")

    assert third == first
    assert stats["used_bytes"] == 64
    assert daedalus._memory_pool_stats()["total_allocations"] == 0


def test_cpu_scratch_allocator_grows_after_reset_for_large_request():
    _reset_pool(True)

    small = daedalus._memory_pool_scratch_allocate(64)
    initial_reserved = daedalus._memory_pool_scratch_stats("cpu")["reserved_bytes"]

    daedalus._memory_pool_reset_scratch("cpu")
    large = daedalus._memory_pool_scratch_allocate(initial_reserved + 64)
    stats = daedalus._memory_pool_scratch_stats("cpu")

    assert small != 0
    assert large != 0
    assert stats["reserved_bytes"] >= initial_reserved + 64
    assert stats["used_bytes"] == initial_reserved + 64
    assert daedalus._memory_pool_stats()["raw_allocations"] == 0


def test_memory_pool_disable_uses_raw_allocations():
    _reset_pool(False)

    for _ in range(3):
        t = daedalus.zeros([512])
        del t
        gc.collect()

    stats = daedalus._memory_pool_stats()
    assert stats["total_allocations"] == 3
    assert stats["raw_allocations"] == 3
    assert stats["reused_allocations"] == 0


def test_repeated_allocations_do_not_double_free_or_crash():
    _reset_pool(True)

    for _ in range(100):
        tensors = [daedalus.zeros([128]) for _ in range(8)]
        del tensors
        gc.collect()

    stats = daedalus._memory_pool_stats()
    assert stats["reused_allocations"] > 0


@pytest.mark.skipif(not daedalus.cuda_enabled(), reason="CUDA is not available")
def test_cuda_repeated_tensor_allocations_reuse_memory():
    _reset_pool(True)

    t = daedalus.zeros([1024]).to("cuda")
    del t
    gc.collect()

    t = daedalus.zeros([1024]).to("cuda")
    del t
    gc.collect()

    stats = daedalus._memory_pool_stats()
    assert stats["reused_allocations"] >= 1
