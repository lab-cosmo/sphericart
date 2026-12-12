import os
import shlex
import subprocess
import sys
import uuid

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
    # here, and the wheel will be compatible with any Python >=3.7. This is
    # tracked in https://github.com/pypa/wheel/issues/185, but until then we
    # manually override the wheel tag.
    def get_tag(self):
        tag = bdist_wheel.get_tag(self)
        # tag[2:] contains the os/arch tags, we want to keep them
        return ("py3", "none") + tag[2:]


class cmake_ext(build_ext):
    """Build the native library using cmake"""

    def run(self):
        source_dir = os.path.join(ROOT, "sphericart")
        build_dir = os.path.join(ROOT, "build", "cmake-build")
        install_dir = os.path.join(os.path.realpath(self.build_lib), "sphericart")

        os.makedirs(build_dir, exist_ok=True)

        # CMAKE_ARGS (set e.g. by conda-forge) comes first, so the options below
        # take precedence. Backslashes are doubled to keep Windows paths intact.
        cmake_args = os.environ.get("CMAKE_ARGS", "")
        if sys.platform == "win32":
            cmake_args = cmake_args.replace("\\", "\\\\")
        cmake_options = shlex.split(cmake_args) + [
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={install_dir}",
            "-DBUILD_SHARED_LIBS=ON",
            f"-DSPHERICART_ARCH_NATIVE={SPHERICART_ARCH_NATIVE}",
            # Do not create multiple versionned files (libsphericart.so.0.5.0,
            # libsphericart.so.0.5, libsphericart.so), but only the main one
            "-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON",
        ]

        # CUDA support uses gpulite for dynamic loading: no CUDA toolkit needed
        # at build time. Disable only on macOS where CUDA is unsupported.
        if sys.platform.startswith("darwin"):
            cmake_options.append("-DSPHERICART_ENABLE_CUDA=OFF")
        else:
            cmake_options.append("-DSPHERICART_ENABLE_CUDA=ON")

        if sys.platform.startswith("darwin"):
            cmake_options.append("-DCMAKE_OSX_DEPLOYMENT_TARGET:STRING=11.0")

        # ARCHFLAGS is used by cibuildwheel to pass the requested arch to the
        # compilers
        ARCHFLAGS = os.environ.get("ARCHFLAGS")
        if ARCHFLAGS is not None:
            cmake_options.append(f"-DCMAKE_C_FLAGS={ARCHFLAGS}")
            cmake_options.append(f"-DCMAKE_CXX_FLAGS={ARCHFLAGS}")

        subprocess.run(
            ["cmake", source_dir, *cmake_options],
            cwd=build_dir,
            check=True,
        )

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
            + "Use `pip install .` or `python setup.py bdist_wheel && pip "
            + "install dist/sphericart-*.whl` to install from source."
        )


if __name__ == "__main__":
    extras_require = {}
    SPHERICART_TORCH = os.path.realpath(os.path.join(ROOT, "sphericart-torch"))
    SPHERICART_JAX = os.path.realpath(os.path.join(ROOT, "sphericart-jax"))

    # when creating a sdist for release, we should never use local dependencies
    SPHERICART_NO_LOCAL_DEPS = os.environ.get("SPHERICART_NO_LOCAL_DEPS", "0") == "1"

    if not SPHERICART_NO_LOCAL_DEPS and os.path.exists(SPHERICART_TORCH):
        # we are building from a checkout

        # add a random uuid to the file url to prevent pip from using a cached
        # wheel for sphericart-torch, and force it to re-build from scratch
        uuid_ = uuid.uuid4()
        extras_require["torch"] = (
            f"sphericart-torch @ file://{SPHERICART_TORCH}?{uuid_}"
        )
    else:
        # installing wheel/sdist
        extras_require["torch"] = "sphericart-torch"

    if not SPHERICART_NO_LOCAL_DEPS and os.path.exists(SPHERICART_JAX):
        # we are building from a checkout

        # add a random uuid to the file url to prevent pip from using a cached
        # wheel for sphericart-jax, and force it to re-build from scratch
        uuid_ = uuid.uuid4()
        extras_require["jax"] = f"sphericart-jax @ file://{SPHERICART_JAX}?{uuid_}"
    else:
        # installing wheel/sdist
        extras_require["jax"] = "sphericart-jax"

    setup(
        version=open(os.path.join("sphericart", "VERSION")).readline().strip(),
        ext_modules=[
            Extension(name="sphericart", sources=[]),
        ],
        cmdclass={
            "build_ext": cmake_ext,
            "bdist_egg": bdist_egg if "bdist_egg" in sys.argv else bdist_egg_disabled,
            "bdist_wheel": universal_wheel,
        },
        package_data={
            "sphericart": [
                "sphericart/lib/*",
                "sphericart/include/*",
            ],
        },
        extras_require=extras_require,
    )
