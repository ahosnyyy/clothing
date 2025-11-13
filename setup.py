from setuptools import setup, find_packages

setup(
    name="detector",
    version="0.1.0",
    description="RT-DETR v2 ONNX Inference Package",
    packages=find_packages(exclude=("tests", "docs")),
    package_data={
        "detector": [
            "configs/*.yaml",
            "default/*.jpg",
        ],
    },
    include_package_data=True,
    install_requires=[
        # ML and data processing
        # Utilities
        "PyYAML==5.3.1",
    ],
    python_requires=">=3.8",
)
