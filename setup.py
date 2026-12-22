from setuptools import setup, Distribution

class NativeBuild(Distribution):
    def has_ext_modules(self):
        return True

setup(distclass=NativeBuild)
