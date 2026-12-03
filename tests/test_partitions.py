import pytest

from asymood.partitions import cifar_frequency_partition, imagenet_lt_partition


def test_cifar_40_20_40_partition() -> None:
    counts = list(range(100, 0, -1))
    partition = cifar_frequency_partition(counts)
    assert len(partition.head) == 40
    assert len(partition.medium) == 20
    assert len(partition.tail) == 40
    assert partition.head == tuple(range(40))
    assert partition.medium == tuple(range(40, 60))
    assert partition.tail == tuple(range(60, 100))


def test_cifar_ties_are_stable_by_class_id() -> None:
    partition = cifar_frequency_partition([5] * 10)
    assert partition.head == (0, 1, 2, 3)
    assert partition.medium == (4, 5)
    assert partition.tail == (6, 7, 8, 9)


def test_imagenet_threshold_boundaries() -> None:
    partition = imagenet_lt_partition([19, 20, 100, 101])
    assert partition.head == (3,)
    assert partition.medium == (1, 2)
    assert partition.tail == (0,)


def test_invalid_partition_fractions_fail() -> None:
    with pytest.raises(ValueError):
        cifar_frequency_partition([5] * 10, head_fraction=0.6, tail_fraction=0.4)
