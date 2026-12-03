from pathlib import Path

import pytest
import torch
from torch import nn

from asymood.checkpoint import load_checkpoint, load_model_state, save_checkpoint
from asymood.config import resolve_config, save_config
from asymood.manifest import checkpoint_for_evaluation, initialize_manifest, update_stage


def test_config_priority(tmp_path: Path) -> None:
    override = tmp_path / "override.yaml"
    override.write_text(
        "data_root: yaml-data\nworkers: 6\nasymood:\n  ehno_radius: 2.0\n",
        encoding="utf-8",
    )
    config = resolve_config(
        "cocl",
        "cifar10",
        override,
        {"data_root": "cli-data", "workers": 2, "ehno_radius": 3.0},
    )
    assert config["data_root"] == "cli-data"
    assert config["workers"] == 2
    assert config["asymood"]["ehno_radius"] == 3.0
    assert config["asymood"]["edft_radius"] == 0.01


def checkpoint_fixture(tmp_path: Path):
    model = nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    config = {"base_method": "pascl", "dataset": "cifar10", "value": 1}
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, scheduler, 2, 0.7, config, "stage1")
    return path, model, optimizer, scheduler, config


def test_checkpoint_round_trip_and_strict_module_prefix(tmp_path: Path) -> None:
    path, model, optimizer, scheduler, config = checkpoint_fixture(tmp_path)
    clone = nn.Linear(3, 2)
    payload = load_checkpoint(path, clone, expected_config=config)
    assert payload["epoch"] == 2
    for expected, actual in zip(model.parameters(), clone.parameters()):
        assert torch.equal(expected, actual)
    prefixed = {f"module.{key}": value for key, value in model.state_dict().items()}
    load_model_state(clone, prefixed)


def test_checkpoint_configuration_mismatch_fails(tmp_path: Path) -> None:
    path, _, _, _, _ = checkpoint_fixture(tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, nn.Linear(3, 2), expected_config={"base_method": "cocl"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for device-mapped RNG state")
def test_cuda_resume_restores_cpu_and_cuda_rng(tmp_path: Path) -> None:
    path, _, _, _, config = checkpoint_fixture(tmp_path)
    expected_cpu = torch.rand(5)
    expected_cuda = torch.rand(5, device="cuda")
    load_checkpoint(path, nn.Linear(3, 2).cuda(), expected_config=config, restore_rng=True, map_location="cuda")
    assert torch.equal(torch.rand(5), expected_cpu)
    assert torch.equal(torch.rand(5, device="cuda"), expected_cuda)


def test_manifest_stage_checkpoint_routing(tmp_path: Path) -> None:
    config = {"base_method": "pascl", "dataset": "cifar10"}
    initialize_manifest(tmp_path, config)
    stage1 = tmp_path / "stage1" / "best.pt"
    stage1_latest = tmp_path / "stage1" / "latest.pt"
    stage2 = tmp_path / "stage2" / "best.pt"
    stage2_latest = tmp_path / "stage2" / "latest.pt"
    stage1.parent.mkdir()
    stage2.parent.mkdir()
    stage1.touch()
    stage1_latest.touch()
    stage2.touch()
    stage2_latest.touch()
    update_stage(
        tmp_path,
        "stage1",
        "completed",
        latest_checkpoint="stage1/latest.pt",
        best_checkpoint="stage1/best.pt",
    )
    update_stage(
        tmp_path,
        "stage2",
        "completed",
        latest_checkpoint="stage2/latest.pt",
        best_checkpoint="stage2/best.pt",
    )
    assert checkpoint_for_evaluation(tmp_path, "stage1") == stage1_latest.resolve()
    assert checkpoint_for_evaluation(tmp_path, "stage2") == stage2_latest.resolve()
