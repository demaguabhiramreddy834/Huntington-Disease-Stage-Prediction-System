# Huntington Disease Stage Prediction System (ANN)

An end-to-end **Artificial Neural Network (ANN)** multiclass classification project predicting the progression stage of Huntington Disease (`Pre-Symptomatic`, `Early`, `Middle`, `Late`) from patient genetic, clinical, motor, cognitive, and biological features.

The standalone training script uses Scikit-learn's `MLPClassifier`, a feed-forward artificial neural network, so it can run without TensorFlow. A Streamlit application provides interactive inference after training.

---

## Project Folder Structure

```text
Huntington_Disease_ANN_Project/
├── data/
│   └── Huntington_Disease_Dataset.csv   # Copy your provided dataset here (48,536 rows, 21 columns)
├── models/                              # Created automatically after running training
│   ├── ann_model.joblib                 # Fitted feed-forward ANN
│   ├── preprocessor.joblib              # Fitted imputers, scaler, and encoder
│   ├── label_encoder.joblib             # Fitted LabelEncoder for Disease_Stage
│   └── metadata.json                    # Column lists & metrics metadata
├── plots/                               # Generated EDA & evaluation figures
├── Huntington_Disease_ANN_Assignment.ipynb  # Complete 14-section Jupyter/Colab notebook
├── train_ann.py                         # Standalone training & experimentation script
├── app.py                               # Dark-theme Streamlit prediction web app
├── requirements.txt                     # Python dependencies
└── README.md                            # Project documentation
```

---

## Dataset Overview
- **Rows:** 48,536 patient records
- **Columns:** 21 (including `Disease_Stage` target variable)
- **Task:** Multiclass Classification (4 classes: `Pre-Symptomatic`, `Early`, `Middle`, `Late`)
- **Missing Values:** `Cognitive_Decline` has 12,119 missing values (handled via imputation).
- **Duplicates:** 0 duplicate rows.
- **Dropped Columns (Irrelevant for Prediction):** `Patient_ID`, `Random_Protein_Sequence`, `Random_Gene_Sequence`

---

## How to Run

### 1. Setup Environment
```bash
pip install -r requirements.txt
```
*(Make sure `Huntington_Disease_Dataset.csv` is placed inside the `data/` folder.)*

### 2. Run the Notebook (Google Colab or Jupyter)
Open `Huntington_Disease_ANN_Assignment.ipynb` in Google Colab or VS Code / Jupyter and run all cells sequentially. It covers every section of the assignment:
1. Objective & Problem Understanding
2. Import Required Libraries
3. Data Collection & Understanding
4. Exploratory Data Analysis (EDA)
5. Data Preprocessing (drop irrelevant cols, impute missing values, One-Hot Encoding, 80/20 train-test split, `StandardScaler` fit on train only)
6. ANN Model Building (Sequential, Input, Hidden Dense layers, Softmax Output)
7. Model Compilation (`adam`, `categorical_crossentropy`, `accuracy`)
8. Model Training (Epochs, Batch Size, Validation Split)
9. Callbacks (`ModelCheckpoint` & `EarlyStopping`)
10. Dropout Experimentation (comparing 0.0, 0.2, 0.3, 0.5)
11. Model Evaluation (Accuracy, Confusion Matrix, Precision, Recall, F1-Score, Train vs Test)
12. Architecture & Hyperparameter Experimentation
13. Final Observations & Saving Artifacts

The notebook is a separate TensorFlow/Keras workflow and requires TensorFlow in a compatible environment. The standalone `train_ann.py` script and Streamlit app use Scikit-learn's MLP ANN instead.

### 3. Run the Standalone ANN Training Script
```bash
py -3.10 train_ann.py
```

The script reads `data/Huntington_Disease_Dataset.csv`, trains and evaluates the ANN, then saves the model and preprocessing artifacts in `models/`.

### 4. Launch the Streamlit App
After training completes:
```bash
py -3.10 -m streamlit run app.py
```
