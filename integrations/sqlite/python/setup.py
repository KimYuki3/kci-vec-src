# The wheel carries a compiled library and no Python extension module: mark it as built for this system only.
import os
from setuptools import setup
from setuptools.dist import Distribution
try:
    from wheel.bdist_wheel import bdist_wheel
except ImportError:
    from setuptools.command.bdist_wheel import bdist_wheel


class BinaryDist(Distribution):
    def has_ext_modules(self): return True


class AnyPython(bdist_wheel):           # one wheel for every Python 3 of this system
    def get_tag(self):
        _, _, plat = super().get_tag()
        plat = os.environ.get("KCIVEC_PLAT") or plat   # the tag of the system the library was built for (manylinux, an older macOS)
        return "py3", "none", plat


setup(distclass=BinaryDist, cmdclass={"bdist_wheel": AnyPython})
