import os
import shlex
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_egg import bdist_egg
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext


ROOT = os.path.realpath(os.path.dirname(__file__))
SPHERICART_ARCH_NATIVE = os.environ.get("SPHERICART_ARCH_NATIVE", "ON")


class universal_wheel(bdist_wheel):
    # When building the wheel, the `wheel` package assumes that if we have a
    # binary extension then we are linking to `libpython.so`; and thus the wheel
    # is only usable with a single python version. This is not the case for
    # here, and the wheel will be compatible with any Python 3. This is
    # tracked in https://github.com/pypa/wheel/issues/185, but until then we
    # manually override the wheel tag.
    def get_tag(self):
        tag = bdist_wheel.get_tag(self)
        # tag[2:] contains the os/arch tags, we want to keep them
        return ("py3", "none") + tag[2:]


class cmake_ext(build_ext):
    """Build the native libraries using cmake"""

    def run(self):
        source_dir = ROOT
        build_dir = os.path.join(ROOT, "build", "cmake-build")
        install_dir = os.path.join(os.path.realpath(self.build_lib), "sphericart/jax")

        os.makedirs(build_dir, exist_ok=True)

        # CMAKE_ARGS (set e.g. by conda-forge) comes first, so the options below
        # take precedence. Backslashes are doubled to keep Windows paths intact.
        cmake_args = os.environ.get("CMAKE_ARGS", "")
        if sys.platform == "win32":
            cmake_args = cmake_args.replace("\\", "\\\\")
        cmake_options = shlex.split(cmake_args) + [
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={install_dir}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DSPHERICART_ARCH_NATIVE={SPHERICART_ARCH_NATIVE}",
            "-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON",
        ]

        # CUDA support uses gpulite for dynamic loading: no CUDA toolkit needed
        # at build time. Disable on macOS (no CUDA) and Windows (JAX has no CUDA
        # support on Windows).
        if sys.platform.startswith("darwin") or sys.platform.startswith("win"):
            cmake_options.append("-DSPHERICART_ENABLE_CUDA=OFF")
        else:
            cmake_options.append("-DSPHERICART_ENABLE_CUDA=ON")

        if sys.platform.startswith("darwin"):
            cmake_options.append("-DCMAKE_OSX_DEPLOYMENT_TARGET:STRING=11.0")

        ARCHFLAGS = os.environ.get("ARCHFLAGS")
        if ARCHFLAGS is not None:
            cmake_options.append(f"-DCMAKE_C_FLAGS={ARCHFLAGS}")
            cmake_options.append(f"-DCMAKE_CXX_FLAGS={ARCHFLAGS}")

        subprocess.run(["cmake", source_dir, *cmake_options], cwd=build_dir, check=True)

        build_command = [
            "cmake",
            "--build",
            build_dir,
            "--parallel",
            "2",  # only two jobs to avoid OOM, we don't have many files
            "--target",
            "install",
        ]
        # On MSVC (multi-config generator) CMAKE_BUILD_TYPE is ignored at
        # configure time; the configuration must be specified at build time.
        if sys.platform == "win32":
            build_command += ["--config", "Release"]

        subprocess.run(build_command, check=True)


class bdist_egg_disabled(bdist_egg):
    """Disabled version of bdist_egg

    Prevents setup.py install performing setuptools' default easy_install,
    which it should never ever do.
    """

    def run(self):
        sys.exit(
            "Aborting implicit building of eggs. "
            "Use `pip install .` to install from source."
        )


if __name__ == "__main__":
    # The wheels are built against the oldest supported jaxlib, and the XLA FFI ABI is
    # stable across versions, so the same wheel works with all the versions in this
    # range. The upper bound should be updated after checking that new versions of JAX
    # work, even if the wheel is built with the oldest version.
    install_requires = [
        "jax >=0.10,<0.13",
        "jaxlib >=0.10,<0.13",
    ]

    setup(
        version=open(os.path.join(ROOT, "sphericart", "VERSION")).readline().strip(),
        install_requires=install_requires,
        ext_modules=[
            Extension(name="sphericart_jax", sources=[]),
        ],
        cmdclass={
            "build_ext": cmake_ext,
            "bdist_egg": bdist_egg if "bdist_egg" in sys.argv else bdist_egg_disabled,
            "bdist_wheel": universal_wheel,
        },
        package_data={
            "sphericart-jax": [
                "sphericart/jax/lib/*",
                "sphericart/jax/include/*",
            ],
        },
    )
