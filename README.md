# Multitask Deep Learning on Saliva FTIR Spectra

## Overview
This project implements a multitask deep learning model using saliva Fourier Transform Infrared (FTIR) spectra data to predict multiple health-related targets simultaneously. The model predicts:

- Age (regression)
- Sex (binary classification)
- Smoking Status (3-class classification)
- Health Status (3-class classification)

The approach leverages a Conv1D backbone with multiple output heads tailored for each prediction task.

## Dataset Description
The dataset used is `simulated_saliva_spectra_500.csv`, containing 500 samples with the following columns:

- `sample_id`: Unique identifier (ignored during training)
- `Age`: Continuous variable, target for regression
- `Sex`: Binary classification target (e.g., Male/Female)
- `SmokingStatus`: 3-class classification target (Never, Former, Current)
- `HealthStatus`: 3-class classification target (Healthy, Diabetic, Periodontitis)
- `F_1800` to `F_900`: Spectral features representing FTIR measurements, used as model input

## Model Architecture
The model consists of:

- A Conv1D backbone that extracts features from the spectral input
- Batch normalization and dropout layers for regularization
- Multiple dense heads for each task:
  - Age prediction head (regression)
  - Sex classification head (binary)
  - Smoking status classification head (3 classes)
  - Health status classification head (3 classes)

This multitask setup allows the model to learn shared representations while optimizing for each task individually.

## Installation

1. Clone the repository.
2. Create a virtual environment and activate it:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # Linux/macOS
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Training Instructions
To train the model, run the training script:

```bash
python ftir_training_optimized.py
```

This script handles data loading, preprocessing, model training with early stopping, and saves the best model as `multi_task_spectral_model.keras`.

## Inference Instructions
To perform inference on new saliva FTIR spectra:

1. Load the saved model:
   ```python
   import tensorflow as tf
   model = tf.keras.models.load_model('multi_task_spectral_model.keras')
   ```
2. Prepare new spectral data in the same format as training input.
3. Use `model.predict()` to obtain predictions for Age, Sex, Smoking Status, and Health Status.

## Example Results
The optimized model achieved the following metrics on the test set:

| Task          | Metric   | Value   |
|---------------|----------|---------|
| Age           | MAE      | 17.35   |
| Sex           | Accuracy | 50.67%  |
| SmokingStatus | Accuracy | 66.67%  |
| HealthStatus  | Accuracy | 77.33%  |

## Future Improvements
- Enhance accuracy by experimenting with data augmentation techniques.
- Explore more advanced architectures or hyperparameter tuning.
- Incorporate additional clinical or demographic features.
- Optimize training for GPU acceleration.
- Extend to other biological sample types or diseases.

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
