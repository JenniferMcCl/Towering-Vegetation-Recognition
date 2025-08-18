from setuptools import setup, find_packages

setup(
    name="towering_vegetation_recognition",
    version="0.1",
    packages=find_packages(include=["ld_modules", "ld_modules.*"]),
    install_requires=[],
)
