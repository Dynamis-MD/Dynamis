"""int64 copy of fairchem's UMA Triton edge kernels.

fairchem's kernels in fairchem.core.models.uma.triton.kernels index with the int32 `tl.program_id(0)`; for large
systems (>= ~26k CH4/O2 atoms) the flat edge offsets overflow int32. patch_fairchem_triton_int64() loads a copy of
that module with every `x = tl.program_id(0)` cast to int64 and rebinds the kernel names in the modules that launch
them. Same arithmetic otherwise (no cost measured). Used by every UMAModel (stock and fused path).
"""

# kernel names in the two modules that launch them (the triton_op wrappers look the kernel up as a module global at
# call time, so rebinding before the first call is enough; also works under torch.compile).
_INT64_DONE = False


def patch_fairchem_triton_int64() -> int:
    """Idempotent. Returns the number of kernel names rebound (0 if already patched / nothing to do)."""
    global _INT64_DONE
    if _INT64_DONE:
        return 0
    import hashlib
    import importlib.util
    import os
    import re
    import tempfile

    import fairchem.core.models.uma.triton.kernels as K
    src = open(K.__file__).read()
    new, n = re.subn(r"(\b\w+)\s*=\s*tl\.program_id\(0\)\s*$", r"\1 = tl.program_id(0).to(tl.int64)", src,
                     flags=re.M)
    if n == 0:
        _INT64_DONE = True
        return 0
    # triton's JIT needs a real source file (inspect.getsource): write the patched copy once per source hash
    h = hashlib.sha1(new.encode()).hexdigest()[:12]
    d = os.path.join(tempfile.gettempdir(), f"dynamis-{os.getuid()}", "fairchem_kernels_i64")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"kernels_i64_{h}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(new)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"_dynamis_fairchem_kernels_i64_{h}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import fairchem.core.models.uma.triton.custom_ops as CO
    import fairchem.core.models.uma.triton.fused_wigner as FW
    rebound = 0
    for m in (CO, FW):
        for name, obj in list(vars(m).items()):
            if getattr(obj, "__module__", None) == K.__name__ and hasattr(mod, name) and obj is getattr(K, name, None):
                setattr(m, name, getattr(mod, name))
                rebound += 1
    _INT64_DONE = True
    return rebound
