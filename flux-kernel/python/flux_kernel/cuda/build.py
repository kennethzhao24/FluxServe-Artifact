# Copyright (c) 2026 FLUX-OSS

"""Shared builder for focused CUDA libraries."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, include_paths, library_paths


_ARCH_SPLIT_RE = re.compile(r"[,;\s]+")
_ARCHITECTURES_WITH_A_SUFFIX = frozenset({"90", "100", "103", "110"})


def normalize_cuda_arch(arch: str) -> str:
    """Normalize Torch/NVCC architecture spellings to an NVCC suffix."""
    value = arch.strip().lower()
    if value.startswith(("sm_", "compute_")):
        value = value.split("_", 1)[1]
    value = value.removesuffix("+ptx")
    suffix = "a" if value.endswith("a") else ""
    value = value.removesuffix("a")
    if "." in value:
        parts = value.split(".")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError(f"invalid CUDA architecture: {arch!r}")
        value = f"{int(parts[0])}{int(parts[1])}"
    if not value.isdigit() or len(value) < 2:
        raise ValueError(f"invalid CUDA architecture: {arch!r}")
    return f"{value}{suffix}"


def parse_cuda_arch_list(value: str) -> tuple[str, ...]:
    """Parse a comma, semicolon, or whitespace separated architecture list."""
    result: list[str] = []
    for token in _ARCH_SPLIT_RE.split(value.strip()):
        if not token:
            continue
        arch = normalize_cuda_arch(token)
        if arch not in result:
            result.append(arch)
    if not result:
        raise ValueError("CUDA architecture list must not be empty")
    return tuple(result)


def nvcc_supported_arches(nvcc: str) -> frozenset[str]:
    """Return SASS architectures advertised by NVCC, or an empty set."""
    try:
        output = subprocess.check_output(
            [nvcc, "--list-gpu-code"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError):
        return frozenset()
    arches = {
        normalize_cuda_arch(match)
        for match in re.findall(r"(?:sm_|compute_)([0-9]+a?)", output)
    }
    # NVCC lists architecture families (for example sm_100) but also accepts
    # feature-specific targets only for selected architecture families.
    arches.update(
        f"{arch.removesuffix('a')}a"
        for arch in tuple(arches)
        if arch.removesuffix("a") in _ARCHITECTURES_WITH_A_SUFFIX
    )
    return frozenset(arches)


def resolve_cuda_arches(
    default_arches: Sequence[str],
    *,
    nvcc: str,
    env: Mapping[str, str] | None = None,
    detected_capability: tuple[int, int] | None = None,
    supported_arches: frozenset[str] | None = None,
    legacy_env_names: Sequence[str] = (),
) -> tuple[str, ...]:
    """Resolve architectures consistently for every Flux Kernel library."""
    env = os.environ if env is None else env
    requested = env.get("FLUX_KERNEL_CUDA_ARCH", "").strip()
    explicit = bool(requested)
    if not requested:
        requested = env.get("TORCH_CUDA_ARCH_LIST", "").strip()
        explicit = bool(requested)
    if not requested:
        for name in legacy_env_names:
            requested = env.get(name, "").strip()
            if requested:
                warnings.warn(
                    f"{name} is deprecated; use FLUX_KERNEL_CUDA_ARCH instead",
                    DeprecationWarning,
                    stacklevel=2,
                )
                explicit = True
                break

    if requested:
        arches = parse_cuda_arch_list(requested)
    else:
        if detected_capability is None:
            try:
                if torch.cuda.is_available():
                    detected_capability = torch.cuda.get_device_capability()
            except Exception:
                detected_capability = None
        if detected_capability is not None:
            major, minor = detected_capability
            base = f"{major}{minor}"
            suffix = "a" if base in _ARCHITECTURES_WITH_A_SUFFIX else ""
            arches = (normalize_cuda_arch(f"{major}.{minor}{suffix}"),)
        else:
            arches = tuple(normalize_cuda_arch(arch) for arch in default_arches)

    supported = nvcc_supported_arches(nvcc) if supported_arches is None else supported_arches
    if supported:
        unsupported = tuple(arch for arch in arches if arch not in supported)
        if unsupported and explicit:
            requested_names = ", ".join(f"sm_{arch}" for arch in unsupported)
            raise RuntimeError(
                f"NVCC at {nvcc} does not support requested architecture(s): "
                f"{requested_names}"
            )
        arches = tuple(arch for arch in arches if arch in supported)
    if not arches:
        raise RuntimeError(f"NVCC at {nvcc} supports none of the requested CUDA architectures")
    return arches


def build_cuda_library(
    root: Path,
    name: str,
    *,
    force: bool,
    verbose: bool,
    default_arches: tuple[str, ...] = ("90", "100a", "120"),
) -> Path:
    source = root / "csrc" / f"{name}.cu"
    objects = root / "objs"
    obj = objects / f"{name}.o"
    library = objects / f"{name}.so"
    stamp = objects / f"{name}.build"
    nvcc = str(Path(CUDA_HOME) / "bin" / "nvcc") if CUDA_HOME is not None else "nvcc"
    arches = resolve_cuda_arches(default_arches, nvcc=nvcc)
    if verbose:
        try:
            cuda_available = torch.cuda.is_available()
            device = torch.cuda.get_device_name() if cuda_available else "<unavailable>"
            capability = (
                torch.cuda.get_device_capability() if cuda_available else "<unavailable>"
            )
            print(
                "Flux Kernel CUDA detection: "
                f"available={cuda_available}, device={device}, "
                f"compute_capability={capability}, resolved_arches={arches}"
            )
        except Exception as exc:
            print(f"Flux Kernel CUDA detection failed: {exc!r}; resolved_arches={arches}")
    private_include = root / "csrc" / "include"
    bundled_include = Path(__file__).resolve().parent / "rmsnorm" / "csrc" / "include"
    includes = [f"-I{root / 'csrc'}"]
    if private_include.exists():
        includes.append(f"-I{private_include}")
    includes.append(f"-I{bundled_include}")
    try:
        import flashinfer

        flashinfer_data = Path(flashinfer.__file__).resolve().parent / "data"
        includes.append(f"-I{flashinfer_data / 'cutlass' / 'include'}")
    except ImportError:
        pass
    includes.extend(f"-I{path}" for path in include_paths(device_type="cuda"))
    libs = [f"-L{path}" for path in library_paths(device_type="cuda")]
    gencodes = [
        flag
        for arch in arches
        for flag in ("-gencode", f"arch=compute_{arch},code=sm_{arch}")
    ]
    flags = ["-std=c++17", "-O3", "--expt-relaxed-constexpr", "--compiler-options=-fPIC",
             f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}", *includes]
    # The stamp names what the library was built from: torch, CUDA, the ABI, nvcc (path, size, time), the flags
    # and the bytes of the source and every header it can include (its own and the bundled FlashInfer headers);
    # its architectures are a line of their own, and a library built for more of them serves a run that needs fewer
    # (a build on a node without a GPU, for the default list, serves an sm_120 node)
    dependencies = sorted({source, *root.glob("csrc/**/*.h"), *root.glob("csrc/**/*.cuh"),
                           *bundled_include.glob("**/*.h"), *bundled_include.glob("**/*.cuh")})
    digest = hashlib.sha256()
    for path in dependencies:
        digest.update(os.path.relpath(path, Path(__file__).resolve().parent).encode() + b"\0" + path.read_bytes())
    try:
        tool = os.stat(nvcc if os.path.isabs(nvcc) else Path(CUDA_HOME or "") / "bin" / "nvcc")
        nvcc_id = f"{nvcc} {tool.st_size} {int(tool.st_mtime)}"
    except OSError:
        nvcc_id = nvcc
    signature = (f"torch={torch.__version__}\ncuda={torch.version.cuda}\nabi={int(torch._C._GLIBCXX_USE_CXX11_ABI)}\n"
                 f"nvcc={nvcc_id}\nflags={' '.join(flags)}\nsources={digest.hexdigest()}\n")

    def current() -> bool:
        if force or not library.exists() or not stamp.exists():
            return False
        lines = stamp.read_text(encoding="utf-8").splitlines(keepends=True)
        built = next((line for line in lines if line.startswith("arch=")), "arch=")
        rest = "".join(line for line in lines if not line.startswith("arch="))
        return rest == signature and set(arches) <= set(built.strip()[len("arch="):].split(","))

    if current():
        return library
    if CUDA_HOME is None:
        raise RuntimeError("CUDA_HOME could not be resolved")
    objects.mkdir(parents=True, exist_ok=True)
    # Under a lock, into temporary files renamed into place: lanes that start together build once, and none can
    # load a half-written library
    with _build_lock(objects / f"{name}.lock"):
        if current():
            return library
        token = f".tmp{os.getpid()}"
        obj_tmp, library_tmp, stamp_tmp = (Path(f"{path}{token}") for path in (obj, library, stamp))
        compile_cmd = [nvcc, *flags[:4], *gencodes, *flags[4:], "-c", str(source), "-o", str(obj_tmp)]
        link_cmd = [os.environ.get("CXX", "g++"), str(obj_tmp), "-shared", *libs, "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
                    "-lc10", "-lc10_cuda", "-lcudart", "-o", str(library_tmp)]
        if verbose:
            print(f"Building flux-kernel {name} for: {', '.join(f'sm_{arch}' for arch in arches)}")
            print(" ".join(compile_cmd)); print(" ".join(link_cmd))
        try:
            subprocess.check_call(compile_cmd); subprocess.check_call(link_cmd)
            stamp_tmp.write_text(signature + f"arch={','.join(arches)}\n", encoding="utf-8")
            os.replace(obj_tmp, obj)
            os.replace(library_tmp, library)
            os.replace(stamp_tmp, stamp)
        finally:
            for path in (obj_tmp, library_tmp, stamp_tmp):
                path.unlink(missing_ok=True)
    return library


@contextlib.contextmanager
def _build_lock(path: Path):
    """An exclusive lock on ``path`` for one build; a filesystem without locks builds unlocked (the renames still
    keep readers from half-written files)."""
    import fcntl

    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError as exc:
            warnings.warn(f"flux-kernel build without a lock on {path}: {exc}")
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)
