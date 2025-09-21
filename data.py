import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import json

np.random.seed(42)
random.seed(42)

# Number of samples
N = 500

# Age groups and nominal counts (used only to set sampling probabilities)
age_groups = {
    "10-19": 60,
    "20-29": 70,
    "30-39": 70,
    "40-49": 70,
    "50-59": 70,
    "60-69": 70,
    "70-79": 40
}

# Generate ages and agegroups for N samples by sampling groups
groups = list(age_groups.keys())
counts = np.array(list(age_groups.values()), dtype=float)
probs = counts / counts.sum()
ages = []
agegroups = []
for _ in range(N):
    g = np.random.choice(groups, p=probs)
    low, high = map(int, g.split('-'))
    ages.append(np.random.randint(low, high+1))
    agegroups.append(g)
ages = np.array(ages)
agegroups = np.array(agegroups)

# Shuffle
indices = np.arange(len(ages))
np.random.shuffle(indices)
ages = np.array(ages)[indices]
agegroups = np.array(agegroups)[indices]

# SampleID
sample_ids = [f"S{str(i).zfill(4)}" for i in range(1, 501)]

# Sex
sex = np.random.choice(['M', 'F'], 500, p=[0.5, 0.5])

# Smoking
smoking = np.random.choice(['Never', 'Former', 'Current'], 500, p=[0.6, 0.2, 0.2])

# Health
health = np.random.choice(['Healthy', 'Diabetic', 'Periodontitis'], 500, p=[0.7, 0.15, 0.15])

# Time since meal
time_meal = np.random.uniform(0.5, 12, 500)

# Instrument
instrument = np.random.choice(['FTIR', 'Raman'], 500, p=[0.6, 0.4])

# Collection date
today = datetime(2025, 9, 20)
two_years_ago = today - timedelta(days=730)
dates = [two_years_ago + timedelta(days=np.random.randint(0, 731)) for _ in range(500)]
dates_str = [d.strftime('%Y-%m-%d') for d in dates]

# Notes
notes = [''] * 500
num_notes = int(500 * 0.05)
note_indices = np.random.choice(500, num_notes, replace=False)
note_types = np.random.choice(['low material', 'partial smear'], num_notes)
for idx, ntype in zip(note_indices, note_types):
    notes[idx] = ntype

# Wavenumbers
step = (1800 - 900) / 99
wavenums = [int(round(1800 - i * step)) for i in range(100)]

col_names = [f"F_{w}" for w in wavenums]

# Base spectrum function
def gaussian(x, mu, sigma, amp):
    return amp * np.exp(- (x - mu)**2 / (2 * sigma**2))

# Base spectra
x = np.array(wavenums)
base_spec = np.zeros(100)

peaks = [
    (1650, 50, 1.0),  # Amide I
    (1550, 40, 0.7),  # Amide II
    (1080, 30, 0.5),  # Phosphate
    (1150, 50, 0.3),  # Carb
    (1000, 50, 0.3)   # Glycosidic
]

for mu, sigma, amp in peaks:
    base_spec += gaussian(x, mu, sigma, amp)

baseline = np.linspace(0.1, 0.05, 100)
base_spec += baseline

base_spectra = np.tile(base_spec, (500, 1))

# Find indices for key bands
idx_1650 = np.argmin(np.abs(x - 1650))
idx_1740 = np.argmin(np.abs(x - 1740))
idx_1080 = np.argmin(np.abs(x - 1080))

# Age effects
age_effect_1650 = -0.002 * ages
base_spectra[:, idx_1650] += age_effect_1650
for di in [-1, 1]:
    if 0 <= idx_1650 + di < 100:
        base_spectra[:, idx_1650 + di] += 0.5 * age_effect_1650

age_effect_1740 = 0.0015 * ages
base_spectra[:, idx_1740] += age_effect_1740
for di in [-1, 1]:
    if 0 <= idx_1740 + di < 100:
        base_spectra[:, idx_1740 + di] += 0.5 * age_effect_1740

frac_phos = np.random.choice([0, 1], 500, p=[0.3, 0.7])
age_effect_1080 = 0.0008 * ages * frac_phos
base_spectra[:, idx_1080] += age_effect_1080
for di in [-1, 1]:
    if 0 <= idx_1080 + di < 100:
        base_spectra[:, idx_1080 + di] += 0.5 * age_effect_1080

# Oxidation / glycation
idx_ox = (x >= 1200) & (x <= 1400)
num_ox = np.sum(idx_ox)
if num_ox > 0:
    age_effect_ox = np.outer(ages, np.ones(num_ox)) * 0.0007 / num_ox
    base_spectra[:, idx_ox] += age_effect_ox

# Smoking effects
for i in range(500):
    if smoking[i] == 'Current':
        base_spectra[i, max(0, idx_1650-2):min(100, idx_1650+3)] *= np.random.uniform(0.92, 0.95)
        base_spectra[i, x < 1200] += np.random.normal(0, 0.01, np.sum(x < 1200))
    elif smoking[i] == 'Former':
        base_spectra[i, max(0, idx_1650-2):min(100, idx_1650+3)] *= np.random.uniform(0.96, 0.98)
        base_spectra[i, x < 1200] += np.random.normal(0, 0.005, np.sum(x < 1200))

# Health effects
for i in range(500):
    if health[i] == 'Diabetic':
        idx_carb = (x >= 1000) & (x <= 1100)
        base_spectra[i, idx_carb] *= 1.05
    elif health[i] == 'Periodontitis':
        idx_am2 = (x >= 1500) & (x <= 1600)
        base_spectra[i, idx_am2] += np.random.normal(0, 0.02, np.sum(idx_am2))

# Instrument effects
for i in range(500):
    if instrument[i] == 'FTIR':
        scale = np.random.normal(1.0, 0.05)
        noise_sigma = np.random.uniform(0.02, 0.05)
    else:
        scale = np.random.normal(0.6, 0.08)
        noise_sigma = np.random.uniform(0.02, 0.05) + 0.01
    base_spectra[i] *= scale
    base_spectra[i] += np.random.normal(0, noise_sigma, 100)

# Baseline drift
for i in range(500):
    coeffs = np.random.normal(0, 0.01, 3)
    poly = np.poly1d(coeffs)
    drift = poly(np.linspace(-1, 1, 100))
    base_spectra[i] += drift

# Biological variability
for i in range(500):
    for mu, _, _ in peaks:
        idx_p = np.argmin(np.abs(x - mu))
        mult = np.random.normal(1, 0.05)
        base_spectra[i, max(0, idx_p-3):min(100, idx_p+4)] *= mult

# Notes effects
for i in range(500):
    if notes[i] == 'low material':
        base_spectra[i] *= 0.5

# Add NAs
num_nas = int(500 * 100 * 0.02)
na_rows = np.random.randint(0, 500, num_nas)
na_cols = np.random.randint(0, 100, num_nas)
for r, c in zip(na_rows, na_cols):
    base_spectra[r, c] = np.nan

# Create DataFrame
data = {
    'SampleID': sample_ids,
    'Age': ages,
    'AgeGroup': agegroups,
    'Sex': sex,
    'SmokingStatus': smoking,
    'HealthStatus': health,
    'TimeSinceLastMeal_hours': time_meal,
    'Instrument': instrument,
    'CollectionDate': dates_str,
    'Notes': notes
}
df = pd.DataFrame(data)
spectral_df = pd.DataFrame(base_spectra, columns=col_names)
df = pd.concat([df, spectral_df], axis=1)

# Clip values
df[col_names] = df[col_names].clip(0, 1.5)

# Save to CSV
df.to_csv('simulated_saliva_spectra_500.csv', index=False)

# Nearest wavenums for summary
nearest_1650 = wavenums[idx_1650]
nearest_1740 = wavenums[idx_1740]
nearest_1080 = wavenums[idx_1080]

# Summary dict
sum_dict = {
    "age_group_counts": df['AgeGroup'].value_counts().to_dict(),
    "mean_age": float(df['Age'].mean()),
    "sd_age": float(df['Age'].std()),
    "mean_F1650": float(df[f'F_{nearest_1650}'].mean()),
    "sd_F1650": float(df[f'F_{nearest_1650}'].std()),
    "mean_F1740": float(df[f'F_{nearest_1740}'].mean()),
    "sd_F1740": float(df[f'F_{nearest_1740}'].std()),
    "mean_F1080": float(df[f'F_{nearest_1080}'].mean()),
    "sd_F1080": float(df[f'F_{nearest_1650}'].std()),
    "num_nas": int(df[col_names].isna().sum().sum()),
    "instrument_counts": df['Instrument'].value_counts().to_dict()
}

# Print summary JSON
print(json.dumps(sum_dict)) 