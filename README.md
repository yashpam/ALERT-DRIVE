# ALERT DRIVE

This project was developed as part of my bachelor’s thesis and focuses on building an image-based system for detecting driver alertness and drowsiness. The goal is to explore how computer vision and deep learning techniques can be used to analyze facial images and identify signs of fatigue or inattention.

## About the project
This work combines image preprocessing, feature extraction, and model training to study whether a machine learning system can classify alertness-related states from visual data. The notebook and supporting scripts demonstrate an early-stage approach for preparing image datasets, extracting face regions, and experimenting with neural network models.

## What is included
- A Jupyter notebook with preprocessing and model experimentation steps
- A reusable Python entry script for loading and preparing image data
- Basic repository files so the folder can be versioned with Git

## Project structure
- src/ALERT_DRIVE.ipynb: main notebook workflow
- src/alert_drive_pipeline.py: starter script for loading images and preparing training data
- requirements.txt: Python dependencies
- data/: place your local dataset folders here

## Setup
1. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Put your dataset in the data folder or update the notebook/script paths to match your local location.

## Usage
- Open the notebook in Jupyter:
  ```bash
  jupyter lab
  ```
- Or run the starter script:
  ```bash
  python src/alert_drive_pipeline.py --data-dir data --face-cascade /path/to/haarcascade.xml
  ```

> The original notebook uses Google Drive paths from Colab. If you want this to run locally, update those paths to your local dataset directory.
