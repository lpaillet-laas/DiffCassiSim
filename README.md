# FROMAGE : Fast Ray-tracing-renderer for Optimization of Modern Architectures with Gradient Evaluation
Code for FROMAGE, the simulator introduced in the paper _The Marginal Importance of Known Distortions and Alignment in CASSI systems_.
The main branch contains the simulator and its subsequent updates.
The codes to reproduce the content of the paper, as well as the reconstruction networks, are in the branch 'TCI'.
To access it :
```
git checkout TCI
```

### Description of the branch TCI
The branch contains all the code and information needed to reproduce the results presented in our paper _The Marginal Importance of Distortions and Alignment in CASSI systems_:
- Our [fork](https://github.com/lpaillet-laas/DiffOptics) of dO, a differentiable ray-tracing framework specifically adapted for coded hyperspectral acquisition rendering
- The four CASSI configurations used in the paper, described as .yml files
- The reconstruction networks (DGSMP, MST, DAUHST, PADUT, RDLUF) adapted to our image sizes and systems' dispersion
- Training and testing scripts as well as datasets to smoothly run the networks and reconstruct coded images

## Description

The simulator FROMAGE uses https://github.com/lpaillet-laas/DiffOptics (dO) as a framework for differentiable ray-tracing.
- FROMAGE is mainly made to simulate systems without rotational symmetry or with an axial break (for instance hyperspectral systems), but can be used with simpler systems too.
- There are many parametrized surfaces, as well as blackboxes for unknown architectures or unusual optical elements.
- The simulator is also interoperable with processing algorithms, allowing gradient flow to optimize parameters of the optical system.
- Methods are already builtin for basic operations like tracing rays with the setup, spot diagram, rendering, ...
- A GUI is provided to get started with system creation.


## Installation

To install FROMAGE, follow the steps below:

1. Clone the repository from Github:

```bash
git clone https://github.com/lpaillet-laas/FROMAGE.git
cd FROMAGE
```

2. Create a dedicated Python environment using Miniforge. If you don't have Miniforge installed, you can find the instructions [here](https://conda-forge.org/download/).

```bash
# Create a new Python environment using the environment file
conda env create -f environment.yml

# Activate the environment
conda activate fromage-env
```

### To use the GUI
```
pip install pyside6==6.10.3
pip install pyvistaqt==0.11.3
```

### To use the reconstruction networks of TCI branch
```
pip install einops==0.7.0
pip install tensorboard==2.16.2
pip install fvcore=0.1.5
```

## Getting started with FROMAGE

The main file containing all the methods and ways to modelize and use a simulated spectral system are found under the `FROMAGE.py` file.
Several tutorials are provided to present several usecases.
`tutorial_object_types.ipynb` shows the surfaces modelized by the simulator and how to create a system as well as basic uses.
`tutorial_sdcassi_simple.ipynb` shows usecases of a full SD-CASSI system with a basic prism.
`tutorial_sdcassi_amici.ipynb` shows usecases of a full SD-CASSI system with a double-Amici prism.
`tutorial_ddcassi_perfect.ipynb` shows usecases of a DD-CASSI system with double-Amici prisms.
`tutorial_ddcassi_proxy.ipynb` shows usecases of a DD-CASSI system with double-Amici prisms and blackboxes used for the lenses.

You can find several other examples on how to use FROMAGE within the `simulator_examples` folder, for instance an optimization routine for the parameters of an Amici prism is depicted in `simulator_examples/system_ice_oeh_sd_optimize_prism.py`.

## GUI

FROMAGE is provided with a GUI to help with system creation and Rays Trace / Spot Diagram / Render. To use it you need to install pyside6 and pyvistaqt.
```
pip install pyside6==6.10.3
pip install pyvistaqt==0.11.3
```
Then you can launch the GUI with :
```
python main_gui.py
```

To cite our work:
```
@ARTICLE{11189878,
  author={Paillet, Léo and Rouxel, Antoine and Carfantan, Hervé and Lacroix, Simon and Monmayrant, Antoine},
  journal={IEEE Transactions on Computational Imaging}, 
  title={The Marginal Importance of Known Distortions and Alignment in CASSI Systems}, 
  year={2025},
  volume={11},
  number={},
  pages={1391-1403},
  keywords={Optical distortion;Dispersion;Distortion;Image reconstruction;Hyperspectral imaging;Optical imaging;Apertures;Rendering (computer graphics);Reconstruction algorithms;Assembly;Compressive sensing;coded-aperture;hyper-spectral imaging;CASSI;optical design;ray-tracing},
  doi={10.1109/TCI.2025.3617235}}
```