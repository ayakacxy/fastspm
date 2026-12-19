"""Build optional Apple Silicon native C/NEON/OpenMP acceleration kernels."""

import argparse
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "src" / "fast_spm_fmri" / "kernels"


def detect_libomp():
    """Locate a libomp prefix containing lib/libomp.dylib."""
    candidates = []
    env_prefix = os.environ.get("LIBOMP_PREFIX")
    if env_prefix:
        candidates.append(Path(env_prefix))
    candidates.extend([
        Path(sys.prefix),
        Path("/opt/homebrew/opt/libomp"),
        Path("/usr/local/opt/libomp"),
    ])
    for prefix in candidates:
        dylib = prefix / "lib" / "libomp.dylib"
        if dylib.is_file():
            return prefix
    return None


def _base_flags(libomp_prefix):
    flags = [
        "clang",
        "-O3",
        "-mcpu=native",
        "-ffp-contract=off",
        "-Wall",
        "-Werror",
        "-dynamiclib",
        "-Xpreprocessor",
        "-fopenmp",
    ]
    inc = libomp_prefix / "include"
    if (inc / "omp.h").is_file():
        flags.append(f"-I{inc}")
    return flags


def _link_flags(libomp_prefix):
    lib = libomp_prefix / "lib"
    return [f"-L{lib}", f"-Wl,-rpath,{lib}", "-lomp"]


def _run_or_print(cmd, *, dry_run=False):
    print("+", " ".join(shlex.quote(str(part)) for part in cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def build_single(name, libomp_prefix, *, dry_run=False):
    source_map = {
        "realign": (KERNELS_DIR / "realign_fit.c", "_realign_fit.dylib", []),
        "segment": (KERNELS_DIR / "segment.c", "_segment.dylib", ["-framework", "Accelerate"]),
        "spatial": (KERNELS_DIR / "spatial.c", "_spatial.dylib", []),
    }
    src, out_name, extra = source_map[name]
    if not src.is_file():
        raise FileNotFoundError(f"Kernel source not found: {src}")
    target = KERNELS_DIR / out_name
    if dry_run:
        cmd = _base_flags(libomp_prefix) + [src, *extra, *_link_flags(libomp_prefix), "-o", target]
        _run_or_print(cmd, dry_run=True)
        return
    with TemporaryDirectory(dir=KERNELS_DIR) as tmp:
        staged = Path(tmp) / out_name
        cmd = _base_flags(libomp_prefix) + [src, *extra, *_link_flags(libomp_prefix), "-o", staged]
        _run_or_print(cmd, dry_run=False)
        staged.replace(target)
    print(f"Installed {target}")


def build_fmg(spm_dir, libomp_prefix, *, dry_run=False):
    spm_src = spm_dir / "src"
    if not (spm_src / "shoot_regularisers.c").is_file():
        return False
    target = KERNELS_DIR / "_segment_fmg.dylib"
    if dry_run:
        print(
            f"+ build _segment_fmg.dylib from {spm_src} -> {target} "
            f"(using libomp at {libomp_prefix})"
        )
        return True
    # Import lazily so standalone builds never require tools.benchmarks at import time.
    sys.path.insert(0, str(REPO_ROOT))
    prev_cwd = Path.cwd()
    try:
        os.chdir(REPO_ROOT)
        from tools.benchmarks.fmg_parallel import build
        from tools.benchmarks.transfer import regularisers

        if spm_dir.resolve() != (REPO_ROOT / "spm").resolve():
            raise ValueError(
                "Building _segment_fmg.dylib currently expects the SPM checkout at ./spm "
                f"(got {spm_dir})."
            )
        with TemporaryDirectory(dir=KERNELS_DIR) as tmp:
            folder = Path(tmp)
            build(folder, "_segment_fmg", regularisers, 4, transfers=True)
            (folder / "_segment_fmg.dylib").replace(target)
    finally:
        os.chdir(prev_cwd)
    print(f"Installed {target}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        nargs="+",
        choices=("all", "realign", "segment", "spatial", "fmg"),
        default=["all"],
        help="Native kernels to build (default: all).",
    )
    parser.add_argument(
        "--spm-dir",
        type=Path,
        default=REPO_ROOT / "spm",
        help="Optional local SPM 26.10.01 source checkout (used only for the fmg kernel).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print detected libomp prefix and build commands without compiling.",
    )
    args = parser.parse_args()

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print(
            f"Platform {platform.system()}/{platform.machine()} uses the portable "
            "NumPy/Numba kernels automatically; no native build required."
        )
        return

    libomp_prefix = detect_libomp()
    if libomp_prefix is None:
        raise SystemExit(
            "libomp.dylib not found. Install OpenMP via Homebrew (`brew install libomp`) "
            "or Conda (`conda install llvm-openmp`), or set LIBOMP_PREFIX."
        )
    print(f"Detected libomp prefix: {libomp_prefix}")

    requested = set(args.kernels)
    if "all" in requested:
        targets = ["realign", "segment", "spatial", "fmg"]
    else:
        targets = [k for k in ("realign", "segment", "spatial", "fmg") if k in requested]

    for name in targets:
        if name == "fmg":
            built = build_fmg(args.spm_dir, libomp_prefix, dry_run=args.dry_run)
            if not built:
                if "all" in requested:
                    print(
                        f"Skipping optional _segment_fmg.dylib (no SPM source checkout at {args.spm_dir}). "
                        "Segmentation will use the portable Numba FMG solver."
                    )
                else:
                    raise SystemExit(
                        f"Cannot build fmg kernel: {args.spm_dir / 'src' / 'shoot_regularisers.c'} not found."
                    )
        else:
            build_single(name, libomp_prefix, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
