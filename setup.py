from setuptools import setup, find_packages

setup(
    name="lightning_storms_prediction",
    version="0.1",
    description="Multiple deep learning models to predict lightning events.",
    author="Miles Weberman, Shaily Desai, Si Gou, Matthew Barrett, Anmol Gupta, Ao Shen, Shile Liu, Ruochen Zhang",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "torch",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "tensorflow",
        "pytest",
        "jupyter",
        "tqdm",
        "opencv-python",
        "pillow",
        "h5py",
        "scipy",
        "torchvision",
        "shutil",
        "skimage",
        "ipython"
    ],
    extras_require={
        "docs": [
            "sphinx",
            "sphinx-autodoc",
            "sphinx-rtd-theme",
            "myst-parser",
        ],
    },
    python_requires=">=3.7",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    include_package_data=True, 
)
