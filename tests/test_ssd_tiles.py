"""The SSD kernel's tile settings (mamba/ssd_triton.py _settings, _tiles): the defaults, and the overrides the tile sweep uses. CPU only."""
import torch

from mamba import ssd_triton as st


def test_defaults_without_the_environment(monkeypatch):
    for k in ("MAMBA_SSD_TILE_Q", "MAMBA_SSD_TILE_P", "MAMBA_SSD_WARPS"):
        monkeypatch.delenv(k, raising=False)
    assert st._settings() == (32, 32, 4)
    assert st._tiles(64, 16, 64, torch.float32) == (32, 16, 32, 2, True, 4)
    assert st._tiles(16, 64, 40, torch.float64) == (16, 64, 32, 2, False, 4)        # the row tile never exceeds the chunk; p 40 -> 2 blocks of 32


def test_overrides_replace_all_three(monkeypatch):
    monkeypatch.setenv("MAMBA_SSD_TILE_Q", "16")
    monkeypatch.setenv("MAMBA_SSD_TILE_P", "64")
    monkeypatch.setenv("MAMBA_SSD_WARPS", "8")
    assert st._settings() == (16, 64, 8)
    assert st._tiles(64, 16, 64, torch.float32) == (16, 16, 64, 1, True, 8)
    assert st._tiles(64, 16, 16, torch.float32) == (16, 16, 16, 1, True, 8)          # p narrower than the p tile: padded width 16
