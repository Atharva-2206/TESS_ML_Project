# Hunting Earths in the Static: An AI Pipeline for TESS Exoplanet Discovery
## Tech Stack
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=Keras&logoColor=white)
![Data Science](https://img.shields.io/badge/Data_Science-10a37f?style=for-the-badge&logo=databricks&logoColor=white)

**Author:** Atharva Deshpande  
**Project:** Independent Astrophysics & Machine Learning Research

## 🔭 Overview
The Transiting Exoplanet Survey Satellite (TESS) generates a massive data deluge that makes human vetting nearly impossible. Within this data, standard automated pipelines face two major challenges:
1. **The Terrestrial Deficit:** Faint, Earth-sized planets are frequently lost in instrumental noise and discarded by strict signal-to-noise ratio (SNR) thresholds.
2. **The Mass-Radius Degeneracy:** A giant planet orbiting a large star produces an identical transit depth to a small planet orbiting a small star, confusing standard 1D Convolutional Neural Networks (CNNs).

This repository houses a hybrid machine-learning pipeline engineered to solve these problems. By utilizing a custom **Tri-Input CNN** and a mathematical **Binned SNR Gatekeeper**, this pipeline prioritizes the high-recall discovery of faint terrestrial worlds while mitigating the "Hallucination Effect" caused by deep learning models overfitting to instrumental static.

---

## Pipeline Architecture

The pipeline is built on TensorFlow/Keras and processes data in three distinct phases:

### 1. Data Processing & Transfer Learning
The model was initially trained on a vetted dataset of ~15,000 Threshold Crossing Events (TCEs) from the Kepler DR24 catalog. To bridge the gap between Kepler and the noisier TESS data, **Synthetic Data Augmentation** was applied, deliberately injecting massive Gaussian noise to hyper-sensitize the neural network to faint targets.

### 2. The Tri-Input CNN
To break the Mass-Radius Degeneracy, the architecture evaluates three parallel inputs:
* **Global View:** Evaluates the entire orbital phase to detect secondary eclipses.
* **Local View:** Scrutinizes the specific morphology and geometry of the transit dip.
* **Auxiliary Data:** A dense branch that ingests the host star's physical radius and mass, providing the AI with the physical context needed to scale the transit depth accurately.

### 3. The Binned SNR Gatekeeper
Training an AI to find extremely faint planets in heavy noise causes it to occasionally classify pure instrumental static as a planet (The "Hallucination Problem"). To restore precision, a deterministic gatekeeper sits in front of the CNN. It requires a mathematically smoothed, binned SNR of at least **2.0**—acting as a trash compactor for raw static without discarding ultra-faint terrestrial signals.

---

## Key Results & Case Studies

The pipeline successfully triages vast datasets, operating at a **>90% terrestrial recall rate** with a baseline precision of ~60%. 

* **The Ultimate Success (TOI-700 d):** Tested blindly on the confirmed habitable-zone Earth analog TOI-700 d, which presents an extremely faint signal (SNR: 2.41). Standard pipelines often delete signals this faint. The Gatekeeper preserved the signal, and the Tri-Input CNN successfully classified the Earth-sized planet with **99.99% confidence**.
* **The False Positive Edge Case (TIC 105706043):** By sheer statistical anomaly, pure instrumental static clustered to register a binned SNR of 2.69, successfully spoofing the mathematical gatekeeper. The hyper-sensitized AI then analyzed the noise and hallucinated a planet with 100% confidence. This case study perfectly highlights the boundaries of standard deviation noise modeling.

---

## Future Work & Development Roadmap

While the current V1 pipeline successfully achieves a high recall for terrestrial candidates, the ~60% precision highlights areas for algorithmic evolution. To scale this architecture for petabyte-level, fully autonomous deployment, the following upgrades are planned:

- [ ] **Advanced Noise Modeling (Gaussian Process Regression):**
  - **The Challenge:** The current standard deviation-based SNR gatekeeper is vulnerable to correlated "red noise" and systematic spacecraft jitter.
  - **The Fix:** Implement Gaussian Processes to accurately model and subtract exact camera thermal noise prior to CNN inference, drastically reducing false positive "hallucinations."

- [ ] **Algorithmic Overhaul (Time-Series Transformers):**
  - **The Challenge:** The Box Least Squares (BLS) period search struggles with ultra-faint targets, as heavy noise spikes corrupt the mathematical folding.
  - **The Fix:** Replace BLS with an Attention-Based Time-Series Transformer, allowing the model to process raw, unfolded light curves and naturally attend to periodic transit dips.

- [ ] **Multi-Modal Integration (Centroid Kinematics):**
  - **The Challenge:** The Tri-Input CNN currently relies exclusively on photometry, leaving it susceptible to Background Eclipsing Binaries (BEBs).
  - **The Fix:** Introduce a fourth input branch to evaluate X/Y pixel centroid shifts during transit events, mathematically ruling out background stars.

- [ ] **Interior Characterization ($J_2$ and $k_2$ Extraction):**
  - **The Next Frontier:** Pivot from planetary detection to interior characterization. Develop a PyTorch-based 1D-CNN designed to extract subtle gravitational equipotential signatures—such as rotational oblateness ($J_2$) and tidal deformation fluid Love numbers ($k_2$)—directly from the transit light curves to break compositional mass-radius degeneracies. 

---
## Installation & Usage

### 1. Clone the Repository
First, clone the repository to your local machine and navigate into the project directory:
```bash
git clone [https://github.com/Atharva-2206/TESS_ML_Project.git](https://github.com/Atharva-2206/TESS_ML_Project.git)
cd TESS_ML_Project
```

### 2. Environment Setup
It is highly recommended to use a dedicated Conda environment to manage the scientific computing dependencies required for this pipeline.

```bash
# Create a new conda environment (optional but recommended)
conda create --name tess-ml python=3.10

# Activate the environment
conda activate tess-ml

# Install the required dependencies
pip install -r requirements.txt

# Install this environment as a kernel for Jupyter
python -m ipykernel install --user --name=tess-ml
```

### 3. VS Code Setup
To run the interactive data pipeline and neural network training notebooks within Visual Studio Code:
1. Open the cloned `TESS_ML_Project` folder in VS Code (**File > Open Folder**).
2. Navigate to the notebooks directory and open `notebooks/01_System_Check.ipynb`.
3. In the **Top Right Corner** of the notebook interface, click **"Select Kernel"**.
4. Choose **"Python Environments"** and select the **`tess-ml`** kernel you just created.

### 4. Running the Pipeline (Scientific Context)
The notebooks in this repository are structured to walk you through the complete data lifecycle:
* **Replication Phase:** Recreating the baseline 1D-CNN architecture originally established by Shallue & Vanderburg (2018) for Kepler data.
* **Extension Phase:** Applying the enhanced Tri-Input CNN and Binned SNR Gatekeeper model to fresh observational data. The current pipeline is configured to process light curves from **TESS Sector 50** (Northern Ecliptic Hemisphere) and **Sector 70** to identify and triage new terrestrial exoplanet candidates.