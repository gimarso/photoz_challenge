# 🌌 Photo-Z Challenge · Marrakesh

[**🚀 Open Photo-Z Lab**](https://colab.research.google.com/github/gimarso/photoz_challenge/blob/74423312e53efe399d2b455cec0e114d4109cb7c/PhotoZ_Guided.ipynb) · [**🏆 Leaderboard**](https://gimarso.github.io/photoz_challenge/)

**Guided lab** · Use one Colab tab. Run the cell once. In Build, name your model and choose the photometry. Photometric errors are optional inputs. Defaults keep J-PAS fluxes as supplied, fill gaps with zero and scale broadband inputs by the training median and MAD. You can change these settings. All tree models accept the full training set. Above 25% training can be much slower and use more memory.

**Submit** · Choose the run, paste the class link once, enter the team alias and PIN and click Submit predictions. The receipt gives the official score. Open Leaderboard from the receipt for live updates. The public GitHub copy can lag. Retry the same saved run if the connection fails. Each team can maintain three model names.

**Uncertainties** · The guided model predicts redshift. A separate calibration uses RMS residuals in 30 bins of predicted redshift on 7,000 reserved objects. The other 28,000 measure validation performance. The Gaussian NLL bonus applies separately to each blind population. It is independent of the data reward.

## 🐍 Python notebook

[**Open the complete notebook in Colab**](https://colab.research.google.com/github/gimarso/photoz_challenge/blob/74423312e53efe399d2b455cec0e114d4109cb7c/Marrakesh.ipynb)

Start with one tab and run the setup once. Train, compare and inspect models in Python. The last cell opens the interactive lab in the same runtime. Set **show_interface** to true and run that cell. Submissions start in preview mode. The class link and PIN are requested privately at submission time.

**Keep both experiments** · Change the model name before training with different settings. To replace a model, confirm the warning. With the same settings, training continues.

### Individual steps

1. [🔭 Explore](https://colab.research.google.com/github/gimarso/photoz_challenge/blob/74423312e53efe399d2b455cec0e114d4109cb7c/step_1_data_visualization.ipynb)
2. [🧠 Build](https://colab.research.google.com/github/gimarso/photoz_challenge/blob/74423312e53efe399d2b455cec0e114d4109cb7c/step_2_train_model.ipynb)
3. [📊 Evaluate](https://colab.research.google.com/github/gimarso/photoz_challenge/blob/74423312e53efe399d2b455cec0e114d4109cb7c/step_3_test_validation.ipynb)
4. [🚀 Submit](https://colab.research.google.com/github/gimarso/photoz_challenge/blob/74423312e53efe399d2b455cec0e114d4109cb7c/step_4_submit_predictions.ipynb)

For separate notebooks, use **save_to_drive** in each to carry trained models from Build to Evaluate and Submit. Close the previous runtime before continuing. The complete notebook works without Drive in a single session.

Anyone with Colab access can explore and train. The private classroom link is distributed separately. The instructor keeps the blind labels and scores submissions. Only an official loss below **0.30** unlocks extra data for that team.

<details><summary>Original local installation guide and previous competition examples</summary>

# Photo-Z Challenge: Environment Setup and Execution Guide

<img src="spectra.png"  width="500"/>


Welcome to the Photo-Z Challenge! This guide provides step-by-step instructions to set up your Python environment, install all required dependencies, and run the machine learning pipeline on your local machine. It is fully compatible with both Windows and macOS.

##  0. Introduction 🌌


Understanding the distance to astronomical objects is one of the central goals of modern astrophysics and cosmology. A key observable used to estimate these distances is the redshift ($z$). In the current standard cosmological model, the Universe began nearly 14 billion years ago in an event known as the Big Bang. Since then, space itself has been expanding, causing distant galaxies to appear as if they are moving away from us.

Because of this expansion, there is a direct relationship between the distance to a galaxy and the speed at which it appears to recede from us. This recession produces a shift in the frequency of the photons emitted by the galaxy, similar to the Doppler effect heard when a passing car changes the pitch of its horn. If an object moves toward us its light becomes blue-shifted, while objects moving away appear red-shifted. Since the Universe is expanding, distant galaxies typically appear redshifted.

In cosmology, the redshift is quantified by the parameter $z$, defined in terms of the observed wavelength $\lambda_{obs}$ and the emitted wavelength $\lambda_{em}$:

$$
\lambda_{obs} = (1 + z)\lambda_{em}
$$

The most accurate way to measure redshift is through spectroscopy. By obtaining a detailed spectrum of an astronomical object and identifying known spectral features (such as hydrogen emission or absorption lines), astronomers can directly measure how much these features have shifted and determine the redshift very precisely. These measurements are known as spectroscopic redshifts.

However, obtaining spectra for millions of objects is observationally expensive and time-consuming. Many modern surveys therefore observe the sky using photometric imaging through multiple filters, either broad-band or narrow-band. Instead of a full spectrum, these surveys measure the brightness of objects through several wavelength bands, producing a coarse sampling of the object’s spectral energy distribution (SED).

Because redshift shifts spectral features across wavelength, an identical object observed at different redshifts will produce different colors when observed through different filters. This opens the possibility of estimating distances using photometry alone, a method known as photometric redshifts (photo-z).

<p align="center">
  <img src="photoz.png" width="750"><br>
  <em>Example of how the spectrum of a galaxy shifts toward longer wavelengths as redshift increases. The shaded regions represent photometric filters. As spectral features move across filters, the observed colours change, allowing redshift to be estimated from photometry.</em>
</p>

As illustrated above, the same object observed at different redshifts produces very different flux measurements in each filter. At low redshift, the spectrum may fall primarily in bluer filters, while at higher redshift the same spectral features shift into redder filters. Machine learning models can exploit these changes in colour patterns to infer the most likely redshift of a source.

In practice, photometric redshift estimation is a challenging problem. Different combinations of galaxy properties — such as stellar age, dust content, metallicity, and star-formation history — can produce very similar observed colours. These degeneracies, together with measurement noise, limited filter coverage, or unusual sources, can lead to large uncertainties or catastrophic errors in the predicted redshift.

Despite these challenges, photometric redshifts are a fundamental tool in modern astronomy because they allow distance estimates for millions of galaxies, enabling large-scale studies of galaxy evolution, dark matter distribution, and the expansion history of the Universe.

In this challenge, participants will develop machine learning models to estimate photometric redshifts from photometric observations. Using a training dataset where the true redshift is known, participants will train predictive models and evaluate their performance on unseen data.


## 1. Prerequisites 🛠️

You must have the following tools installed on your system before beginning: 🚀

* 🐙 **Git:** Required to download the repository and version control your changes. You can download and install it from the official Git website (https://git-scm.com/downloads).
* 🐍 **Miniconda (Recommended) or Anaconda:** This is the most reliable way to manage Python environments and complex libraries across different operating systems. Download it from the official Anaconda website (https://docs.anaconda.com/free/miniconda/).



## 2. Directory Structure & Data Download 📂

For the pipeline to run smoothly without modifying any paths in the code, you need to set up a specific folder structure. The datasets must be placed in a data folder located at the level above the code repository. 


**Step 2.1:**  Create the directory structure

From your terminal, prepare your workspace by creating the necessary folders and cloning the repository to your local machine. 

```bash
git clone [https://github.com/gimarso/photoz_challenge.git](https://github.com/gimarso/photoz_challenge.git)
cd photoz_challenge
```

**Step 2.2:**  Download the Challenge Datasets 📥

The synthetic data (mocks) used for the challenge are hosted on the cloud of the Instituto de Astrofísica de Andalucía (IAA-CSIC).

* **Option A**: Direct Download (Browser)
Click on the following public link to download the complete folder as a ZIP file, and then extract its contents into your newly created Workspace_Folder/data directory:
```bash
https://cloud.iaa.es/index.php/s/mJmJMd5CQamyxoL/download
```
* **Option B**: Command Line (Terminal)
If you are working on a remote server or prefer using the terminal, you can download and extract the ZIP file directly into your data folder:
```bash
cd data
wget -O photoz_challenge_data.zip "https://cloud.iaa.es/index.php/s/mJmJMd5CQamyxoL/download"
```
Extract the data (.h5 files)
```bash
python unzip.py
```
Clean up the zip file to save space and rearange the data folder
```bash
rm photoz_challenge_data.zip
mv photoz_data/* .
rm -rf photoz_data 
```



Your final workspace should look exactly like this: 👇

```text
Workspace_Folder/ 🖥️
├── data/ 📁
│   ├── training_set.h5 📄
│   ├── validation_set.h5 📄
│   └── blind_test_set.h5 📄
└── photoz_challenge/ 💻
    ├── config.yaml ⚙️
    ├── train_model.py 🐍
    └── ...
```


## 3. Download and Environment Setup ⬇️💻

Open your terminal (macOS 🍎) or Anaconda Prompt (Windows 🪟) and execute the following commands in order. 


**Step 3.1:** Create the virtual environment with a base Python 3.10 installation using Conda, and activate it.  You must do this every time you open a new terminal to run the project. ⚠️

```bash
conda create -n photoz_env python=3.10 -y
conda activate photoz_env
```

**Step 3.2:** Install all necessary dependencies (PyTorch, Pandas, Matplotlib, JupyterLab, etc.) using `pip` and the `requirements.txt` file. This hybrid approach ensures optimal compatibility and faster installation. 

```bash
pip install --upgrade pip
pip install -r requirements.txt
```




## 4. Running the Pipeline (Step‑by‑Step with Jupyter Notebooks) 📓🚀

The recommended way to participate in the Photo‑Z Challenge is through the provided **Jupyter Notebooks**, which guide you through the full workflow step by step.

This approach allows you to **visualize the data, train models, evaluate performance, and prepare submissions interactively**.

### Step 1 — Data Exploration & Visualization 🔍📊

Notebook: `step_1_data_visualization.ipynb`

The first step is to **explore and understand the datasets** before training any models.

In this notebook you will:

- Inspect the **training, validation, and blind datasets**
- Visualize **redshift distributions**
- Explore **color–magnitude relations**
- Inspect **example SEDs**
- Identify potential **selection effects or biases**

Understanding the data is essential before designing or training any machine learning model.



### Step 2 — Train Your Model 🧠🏋️

Notebook: `step_2_train_model.ipynb`

In this step you will train your machine learning model using the **training dataset**.

The notebook includes baseline implementations such as:

- **Artificial Neural Network (ANN)**
<p align="center">
  <img src="ANN.png" alt="" width="800"/>
</p>

- **Random Forest (RF)**
<p align="center">
  <img src="RF.png" alt="" width="800"/>
</p>

The Random Forest can estimate prediction uncertainty using the **standard deviation across trees**, while the ANN allows flexible architecture design.

You can tune model hyperparameters through the `config.yaml` file, including:

- `hidden_layers`
- `dropout_rates`
- `epochs`
- `learning_rate`
- `n_estimators`
- `max_depth`

These baseline models are only starting points — teams are encouraged to design **their own models and improvements**.


---

### Step 3 — Validation & Performance Evaluation 📉📈

Notebook: `step_3_test_validation.ipynb`

This notebook evaluates the trained model using the **validation dataset**.

It generates diagnostic plots and metrics such as:

- **Predicted vs True Redshift scatter plots**
- **Bias, σ_NMAD, and Outlier Fraction**
- Performance as a function of **magnitude and redshift**
- Optional **Negative Log‑Likelihood (NLL)** analysis for probabilistic models

These diagnostics help identify:

- Biases in the predictions
- Performance degradation at faint magnitudes
- Model limitations or systematic trends

Participants are encouraged to **add their own diagnostic plots** to better understand their models.

---

### Step 4 — Generate the Challenge Submission 🏆

Notebook: `step_4_submit_predictions.ipynb`

The final step is to run inference on the **blind test dataset**.

This dataset **does not include true redshifts**, so it should only be used to generate predictions for submission.

Running this notebook will produce a CSV file containing:

- `Z_PRED` → predicted redshift
- `Z_PRED_STD` → predicted uncertainty (if available)

You can submit as mnay prediction as you wish. The last file you send  will be used as the **final challenge submission**.

---

## 5. Running the Pipeline (Command Line) 🏃‍♂️💻

Although the recommended workflow uses **Jupyter Notebooks**, the pipeline can also be executed directly from the command line.

This is useful for:

- running experiments on **remote servers**
- executing **automated training runs**
- integrating the pipeline into larger workflows

Once your environment is activated and the data is in `./data/`, the stages of the pipeline can be executed sequentially:

### Step 1 —Visualize Datasets

Generate diagnostic plots to inspect your data (such as **Redshift distribution** or **Color-Magnitude** diagrams ):

```bash
python plot_distributions.py --file ./data/validation_set.h5
```
You can also visualize the Spectral Energy Distribution of galaxies and QSOs for specific objects:

```bash
python plot_SED_objects.py
```

### Step 2 — Train the Model


```bash
python train_model.py
```

### Step 3 — Evaluate on Validation Set

```bash
python test_validation.py
```

### Step 4 - Generate the Challenge Submission

```bash
python submit_predictions.py
```

The outputs (models, plots, and submission files) will be saved in the corresponding project directories.



## 6. Model Evaluation & Challenge Metrics 🏆📉

The evaluation of models submitted to the Photo-Z Challenge is designed to test standard predictive accuracy, robustness against Out-of-Distribution (OOD) data, and the ability to estimate predictive uncertainty. 

### 6.1 Training Set Composition 📊
The model will learn from a baseline dataset representing nominal observational conditions. The training set is composed of: 
* 🌌 **Galaxies**: 300,000 samples restricted to redshifts where z < 1.
* ✨ **QSOs (Quasars)**: 20,000 samples with redshift in the range 0 < z < 4.


### 6.2 Validation Set Composition 🧪
To monitor overfitting and assist in hyperparameter tuning during the training phase, a validation set is provided with the same underlying distribution as the training data: 
* 🌌 **Galaxies**: 30,000 samples with z < 1.
* ✨ **QSOs**: 5,000 samples with redshift in the range 0 < z < 4.

### 6.3 Test Set & Out-of-Distribution (OOD) Scenarios 🌪️🔬
The final test set consists of 150,000 total unique instances divided equally into five distinct categories of 30,000 samples each to rigorously test model resilience: 
* 🟢 **GALAXY_ID**: The baseline control group consisting of standard galaxies with z < 1.
* 🕳️ **GALAXY_MISSING_BANDS (OOD)**: Galaxies where between 50% and 100% of the J-PAS photometric bands have been randomly masked and replaced with NaN values.
* 📈 **GALAXY_OFFSET (OOD)**: Galaxies where between 0 and 20 photometric bands have been multiplied by an extreme random offset factor ranging between -20 and 20.
* 🔭 **GALAXY_HIGH_Z (OOD)**: Galaxies located at higher redshifts beyond the training distribution, i.e. 1 < z < 1.6
* 🌠 **QSO**: Quasars with redshift in the range 0 < z < 4.

### 📊 6.4 Optimization Metrics

For each category, predictions are evaluated by comparing the predicted redshift ($z_{pred}$) to the true redshift ($z_{true}$). We define the redshift error as $\Delta z = z_{pred} - z_{true}$. 📏

The specific metrics optimized are:

* ⚖️ **Bias**: Measured as the median of the redshift error.
* 🔍 **Precision ($\sigma_{NMAD}$)**: The Normalized Median Absolute Deviation, which provides a robust measure of the spread of the error. It is defined as:

  $$1.4826 \times \mathrm{median}\left(\frac{|\Delta z - Bias|}{1 + z_{true}}\right)$$

* 🚩 **Outlier Fraction ($\eta$)**: The proportion of "catastrophic failures" 🙀 where the prediction deviates significantly from the truth. An outlier is defined as any prediction where:
  
  $$|\Delta z| > 0.15 \cdot (1 + z_{true})$$

### 🎯 6.5 Model Uncertainty (NLL) 🎲

Models are highly encouraged to predict not just a point estimate ($z_{pred}$), but also the uncertainty of that prediction via a standard deviation column (`Z_PRED_STD`, denoted as $\sigma$). If provided, the pipeline calculates the Negative Log-Likelihood (NLL) to evaluate the quality of these confidence bounds. Assuming a Gaussian error distribution, the NLL for a given prediction is defined as:

$$NLL = \frac{1}{2} \ln(2\pi\sigma^2) + \frac{(z_{pred} - z_{true})^2}{2\sigma^2}$$

Models that successfully predict reliable uncertainties will receive a reduction in their loss via a bonus reward! 🎁✨ This is calculated using the mean NLL ($\overline{NLL}$) as follows ⬇️:

$$Bonus_{NLL} = 0.05 \times \max(0, 1.0 - \overline{NLL})$$

### 🏆 6.6 The Challenge Loss Function

The ultimate ranking in the challenge is determined by a Loss function. 🥇

First, the loss for each individual data category ($Loss_{cat}$) is calculated by combining the absolute Bias, the $\sigma_{NMAD}$, and the Outlier Fraction ($\eta$), while subtracting the uncertainty bonus: 

$$Loss_{cat} = |Bias| + \sigma_{NMAD} + \eta - Bonus_{NLL}$$

Finally, the total score is computed as the weighted sum of the individual category losses: 

$$Loss_{Total} = \sum_{cat} W_{cat} \times Loss_{cat}$$

The weights ($W_{cat}$) reflect the challenge priorities, placing heavy emphasis on standard performance while enforcing baseline OOD robustness: 

* 🌌 **GALAXY_ID**: 0.30
* 👻 **GALAXY_MISSING_BANDS**: 0.20
* 📏 **GALAXY_OFFSET**: 0.20
* 🔭 **GALAXY_HIGH_Z**: 0.20
* ✨ **QSO**: 0.10

### 🎁 6.7 Scalability Bonus: Level Up!

For Marrakesh, an official blind-test loss **strictly below 0.30** unlocks extra training and validation data for the whole team. The validation estimate does not qualify. Later submissions keep the reward.

In the guided lab, enter the team PIN again in Submit and click **Get extra data** (400 MB). In Build, enable **Extra data**. After excluding repeated IDs, this adds 319,199 training examples and 34,897 validation examples for the learning curve. Evaluate keeps the original comparison sample.


## 🏁 7. COMPETITION RESULTS 

Get a glimpse of the action! ⚡ Below are some examples of how the competition tracking and the final standings will look:

<p align="center">
  <img src="metrics.png" alt="Evaluation Metrics Overview" width="800"/>
  <br>
  <em>📈 Real-time performance tracking for your models!</em>
</p>

<p align="center">
  <img src="Leaderoard.png" alt="Leaderboard Preview" width="800"/>
  <br>
  <em>🏆 The race to the top: how the Leaderboard will be displayed.</em>
</p>

> [!NOTE]
> 💡 **Please note:** The images above are **mockups** to show you the look and feel of the competition. Your actual results will appear here once the challenge kicks off! 🚀

</details>
