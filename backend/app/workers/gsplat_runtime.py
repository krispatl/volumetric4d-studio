"""Blackwell/Windows bootstrap for the optional gsplat quality renderer.

The application venv uses PyTorch's CUDA 12.8 runtime, while this machine's
system-wide compiler is CUDA 12.1.  A small NVIDIA Conda CUDA 12.8 toolchain is
therefore kept under ``backend/.cuda-toolkit``.  This module selects it only for
JIT extension builds; it does not change the display driver or system CUDA.

gsplat 1.5.3 predates two Windows fixes now present on its upstream main branch:
``WIN32_LEAN_AND_MEAN`` (avoids the Windows RPC ``small`` macro corrupting a
PyTorch header) and PyTorch 2.11's extended private JIT signature.  The narrow
adapter below supplies those build flags/signature defaults without modifying
the installed package.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Callable

BACKEND_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CUDA_HOME = BACKEND_ROOT / ".cuda-toolkit" / "Library"
LOCAL_EXTENSION_CACHE = BACKEND_ROOT / ".torch_extensions"


def _prepend_path(path: Path) -> None:
    current = os.environ.get("PATH", "")
    path_text = str(path)
    entries = current.split(os.pathsep) if current else []
    if path_text.casefold() not in {entry.casefold() for entry in entries}:
        os.environ["PATH"] = f"{path_text}{os.pathsep}{current}"


def _latest_msvc_bin() -> Path | None:
    roots = (
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC"),
    )
    candidates: list[Path] = []
    for root in roots:
        if root.is_dir():
            candidates.extend(
                version / "bin" / "Hostx64" / "x64"
                for version in root.iterdir()
                if (version / "bin" / "Hostx64" / "x64" / "cl.exe").is_file()
            )
    return max(candidates, key=lambda path: path.parent.parent.parent.name, default=None)


def _activate_msvc_environment() -> None:
    # Setuptools already implements the awkward vcvars64 command quoting and
    # returns the resulting environment without modifying the parent shell.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from setuptools._distutils._msvccompiler import _get_vc_env

        environment = _get_vc_env("x86_amd64")
    for key in ("include", "lib", "libpath"):
        value = environment.get(key)
        if value:
            os.environ[key.upper()] = value


def configure_build_environment() -> None:
    """Select the project-local CUDA compiler and conservative cache defaults."""
    if sys.platform != "win32":
        return
    nvcc = LOCAL_CUDA_HOME / "bin" / "nvcc.exe"
    if nvcc.is_file():
        # Process-local override only: the host's persistent CUDA_PATH still
        # points at 12.1, which cannot compile PyTorch 2.11/Blackwell kernels.
        os.environ["CUDA_HOME"] = str(LOCAL_CUDA_HOME)
        os.environ["CUDA_PATH"] = str(LOCAL_CUDA_HOME)
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        _prepend_path(LOCAL_CUDA_HOME / "bin")
    _activate_msvc_environment()
    compiler = _latest_msvc_bin()
    if compiler is not None:
        _prepend_path(compiler)
        # Tell PyTorch its developer environment is already active. Without
        # this marker PyTorch reconstructs vcvars and replaces PATH, dropping
        # the explicit compiler directory inside Codex-launched processes.
        os.environ.setdefault("VSCMD_ARG_TGT_ARCH", "x64")
        os.environ.setdefault("VSCMD_ARG_HOST_ARCH", "x64")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(LOCAL_EXTENSION_CACHE))
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    os.environ.setdefault("MAX_JOBS", "2")


def _patch_torch_jit_for_windows() -> None:
    if sys.platform != "win32":
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import torch.utils.cpp_extension as cpp_extension

    original = cpp_extension._jit_compile
    if getattr(original, "_volumetric4d_windows_patch", False):
        return

    def patched(
        name,
        sources,
        extra_cflags=None,
        extra_cuda_cflags=None,
        *args,
        **kwargs,
    ):
        cflags = [flag for flag in (extra_cflags or []) if flag != "-Wno-attributes"]
        cuda_flags = list(extra_cuda_cflags or [])
        for flag in ("/std:c++20", "/Zc:preprocessor", "-DWIN32_LEAN_AND_MEAN"):
            if flag not in cflags:
                cflags.append(flag)
        for flag in (
            "-std=c++20",
            "-allow-unsupported-compiler",
            "-Xcompiler",
            "/Zc:preprocessor",
            "-DWIN32_LEAN_AND_MEAN",
        ):
            if flag not in cuda_flags:
                cuda_flags.append(flag)
        compiler_bin = _latest_msvc_bin()
        if compiler_bin is not None and not any(
            flag in {"-ccbin", "--compiler-bindir"} for flag in cuda_flags
        ):
            cuda_flags.extend(["-ccbin", str(compiler_bin)])

        # gsplat 1.5.3 calls the pre-PyTorch-2.7 positional shape first.
        # Translate that one shape explicitly to PyTorch 2.11; newer callers
        # already include the SYCL slots and can pass through unchanged.
        if len(args) == 4 and "with_sycl" not in kwargs:
            extra_ldflags, extra_include_paths, build_directory, verbose = args
            linker_flags = list(extra_ldflags or [])
            conda_cuda_lib = LOCAL_CUDA_HOME / "lib"
            conda_lib_flag = f"/LIBPATH:{conda_cuda_lib}"
            if (conda_cuda_lib / "cudart.lib").is_file() and conda_lib_flag not in linker_flags:
                linker_flags.append(conda_lib_flag)
            return original(
                name,
                sources,
                cflags,
                cuda_flags,
                None,
                linker_flags,
                extra_include_paths,
                build_directory,
                verbose,
                kwargs.pop("with_cuda", None),
                None,
                kwargs.pop("is_python_module"),
                kwargs.pop("is_standalone"),
                kwargs.pop("keep_intermediates", True),
                **kwargs,
            )
        return original(name, sources, cflags, cuda_flags, *args, **kwargs)

    patched._volumetric4d_windows_patch = True
    cpp_extension._jit_compile = patched


def get_rasterization() -> Callable:
    """Return gsplat.rasterization after applying the local build bootstrap."""
    configure_build_environment()
    _patch_torch_jit_for_windows()
    from gsplat import rasterization

    return rasterization
