from setuptools import find_packages, setup

setup(
    name="pypuf-tandv",
    version="0.1.0",
    packages=find_packages(include=["pypuf*"]),
    package_data={"pypuf.simulation": ["tech_profiles/*.json"]},
    include_package_data=True,
)
