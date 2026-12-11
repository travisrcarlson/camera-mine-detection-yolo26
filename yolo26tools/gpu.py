"""Whether this PyTorch build can run code on the GPU, by CUDA's compatibility rules.

Machine code (cubin) built for compute capability X.y runs on a device X.z with z >= y; PTX built for
X.y is compiled for any device of compute capability X.y or later; code built for one architecture
only (a suffix such as sm_90a) runs on that architecture alone. So Colab's L4 (compute capability 8.9)
runs a build that lists sm_86 but not sm_89.
"""
import re

_ENTRY = re.compile(r"(sm|compute)_(\d+)(\d)([af]?)")


def has_kernels(arch_list, capability):
    """True if any entry of ``torch.cuda.get_arch_list()`` runs on a device of ``capability`` (major, minor)."""
    device = tuple(capability)
    for entry in arch_list:
        m = _ENTRY.fullmatch(entry)
        if not m:
            continue
        kind, built, suffix = m.group(1), (int(m.group(2)), int(m.group(3))), m.group(4)
        if suffix:
            if built == device:
                return True
        elif kind == "sm":
            if built[0] == device[0] and built[1] <= device[1]:
                return True
        elif built <= device:
            return True
    return False
