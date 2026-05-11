"""
Setup script for Breast Cancer MRI Lesion Detection
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
if readme_file.exists():
    long_description = readme_file.read_text(encoding='utf-8')
else:
    long_description = "Breast Cancer MRI Lesion Detection using Swin3D models"

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
if requirements_file.exists():
    requirements = requirements_file.read_text().strip().split('\n')
    requirements = [r.strip() for r in requirements if r.strip() and not r.startswith('#')]
else:
    requirements = [
        'torch>=2.0.0',
        'torchvision>=0.15.0',
        'numpy>=1.24.0',
        'pandas>=2.0.0',
        'scikit-learn>=1.3.0',
        'nibabel>=5.1.0',
        'pydicom>=2.3.1',
        'SimpleITK>=2.2.1',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'tqdm>=4.65.0',
        'PyYAML>=6.0',
        'tensorboard>=2.13.0',
        'einops>=0.6.1',
    ]

setup(
    name='breast-cancer-mri-detection',
    version='1.0.0',
    author='Your Name',
    author_email='your.email@university.edu',
    description='Swin3D Models for Breast Cancer Lesion Detection and Classification',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/breast-cancer-mri-detection',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Medical Science Apps.',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
    python_requires='>=3.8',
    install_requires=requirements,
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=4.0.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
            'mypy>=1.0.0',
        ],
        'wandb': [
            'wandb>=0.15.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'breast-mri-train=src.main:main',
            'breast-mri-test=src.test.test_all:main',
            'breast-mri-augment=src.data.augmentation:main',
        ],
    },
    include_package_data=True,
    package_data={
        '': ['configs/*.yaml'],
    },
    zip_safe=False,
    keywords='deep-learning medical-imaging breast-cancer mri swin-transformer segmentation',
    project_urls={
        'Bug Reports': 'https://github.com/yourusername/breast-cancer-mri-detection/issues',
        'Source': 'https://github.com/yourusername/breast-cancer-mri-detection',
        'Documentation': 'https://github.com/yourusername/breast-cancer-mri-detection/wiki',
    },
)