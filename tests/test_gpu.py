"""The GPU check accepts any device this PyTorch build can run code on, by CUDA's compatibility rules,
not only a device whose exact architecture is listed (Colab's L4, sm_89, runs sm_86 code)."""
from pathlib import Path

from yolo26tools.gpu import has_kernels

ROOT = Path(__file__).resolve().parents[1]
COLAB = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]  # Colab's PyTorch 2.14.1+cu130, 2026-12-11


def test_listed_architectures_pass():
    assert has_kernels(COLAB, (12, 0))  # G4, RTX PRO 6000 Blackwell
    assert has_kernels(COLAB, (8, 0))  # A100
    assert has_kernels(COLAB, (7, 5))  # T4


def test_l4_runs_the_sm86_code():
    assert has_kernels(COLAB, (8, 9))


def test_code_for_a_later_minor_is_refused():
    assert not has_kernels(["sm_86"], (8, 0))


def test_code_for_another_major_is_refused():
    assert not has_kernels(["sm_86"], (9, 0))
    assert not has_kernels(["sm_90"], (12, 0))


def test_ptx_compiles_for_the_same_or_a_later_device():
    assert has_kernels(["sm_90", "compute_90"], (12, 0))
    assert not has_kernels(["compute_90"], (8, 6))


def test_architecture_specific_code_runs_only_on_its_own_device():
    assert has_kernels(["sm_90a"], (9, 0))
    assert not has_kernels(["sm_90a"], (10, 0))


def test_nothing_listed_is_refused():
    assert not has_kernels([], (8, 9))


def test_notebook_uses_the_compatibility_check():
    source = (ROOT / "notebooks" / "src" / "02_train_export.py").read_text(encoding="utf-8")
    assert "has_kernels(torch.cuda.get_arch_list(), cap)" in source
    assert "assert arch in torch.cuda.get_arch_list()" not in source
