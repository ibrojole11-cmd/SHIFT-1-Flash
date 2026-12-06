from model import ModelConfig
from training.resources import estimate_parameter_count, inspect_resources


def test_resource_report_is_per_gpu_and_reports_runtime_context(tmp_path):
    config = ModelConfig(vocab_size=300, max_seq_len=8, n_layer=1, n_head=2, d_model=16, d_ff=32)
    report = inspect_resources(config, batch_size=1, output_dir=tmp_path / "checkpoints")
    assert report["parameters"] == estimate_parameter_count(config)
    assert report["gpu_memory_is_aggregated"] is False
    assert report["trainer_uses_single_gpu"] is True
    assert isinstance(report["gpus"], list)
    assert "kaggle_environment" in report
    assert report["disks"]["output"]["free_bytes"] > 0
