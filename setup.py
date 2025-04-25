import setuptools

with open('README.md', mode='r', encoding='utf-8', errors='ignore') as fh:
    long_description = fh.read()
    

with open("requirements.txt", "r") as f:
    requirements = f.readlines()

setuptools.setup(
    name='msi-atlas',
    version='1.0.0',
    author='Jacob Gildenblat',
    author_email='jacob.gildenblat@gmail.com',
    description='Creating functional/anatomical atlases from MSI data.',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/jacobgil/msi-atlas',
    Project_urls={
        'Bug Tracker': 'https://github.com/jacobgil/msi-atlas/issues',
    },
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.8',
    packages=setuptools.find_packages(
            include=["msi-atlas"]),
    install_requires=requirements)
