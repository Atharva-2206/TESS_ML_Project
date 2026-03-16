TESS Sector 50 Exoplanet Detection using Deep LearningA "Replication + Extension" project applying 1D-Convolutional Neural Networks (CNNs) to detect exoplanet transits in TESS light curve data.Project Structuredata/: Stores large FITS files and processed numpy arrays (Ignored by Git).data/raw/: Raw downloads from MAST.data/processed/: Cleaned, phase-folded validation sets.notebooks/: Jupyter Notebooks for analysis and experimentation.src/: Reusable Python source code (data loaders, model definitions).models/: Saved TensorFlow/Keras models.Quick Start1. PrerequisitesEnsure you have Miniforge or Anaconda and VS Code installed.2. Environment SetupOpen your terminal/command prompt in this folder and run:# Create the environment from the yml file
conda env create -f environment.yml

# Activate the environment
conda activate tess-ml

# Install this environment as a kernel for Jupyter
python -m ipykernel install --user --name=tess-ml
3. VS Code SetupOpen this folder in VS Code (File > Open Folder).Open notebooks/01_System_Check.ipynb.Top Right Corner: Click "Select Kernel" -> "Python Environments" -> tess-ml.Scientific ContextReplication: Recreating the CNN architecture from Shallue & Vanderburg (2018).Extension: Applying the model to TESS Sector 50 (Northern Ecliptic Hemisphere) and Sector 70 to identify new candidates.