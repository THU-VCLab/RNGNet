"""Setup script for RNGNet - compiles RNGNet.py to a Cython extension.

Usage:
    python setup.py build_ext --inplace

This will generate RNGNet.so which can be imported directly.
"""
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
import os

# Get numpy include directory
numpy_include = numpy.get_include()

# Define the extension
extensions = [
    Extension(
        'RNGNet',
        sources=['RNGNet.py'],
        include_dirs=[numpy_include],
        extra_compile_args=['-O3', '-Wno-unused-function'],
    )
]

# Setup configuration
setup(
    name='RNGNet',
    version='1.0.0',
    description='RNGNet - 6-DoF Grasp Detection Network',
    author='RNGNet Team',
    ext_modules=cythonize(extensions,
                          language_level='3',
                          compiler_directives={
                              'embedsignature': True,
                              'language_level': 3,
                          }),
    install_requires=[
        'torch>=1.8.0',
        'torchvision>=0.9.0',
        'numpy>=1.19.0',
        'scipy>=1.5.0',
        'Pillow>=8.0.0',
    ],
    extras_require={
        'viz': ['open3d>=0.13.0', 'matplotlib>=3.3.0', 'opencv-python>=4.5.0'],
    },
    python_requires='>=3.7',
)
