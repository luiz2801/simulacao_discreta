import sys
import os

# Adiciona o diretório src/ ao path para importar os módulos da biblioteca
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import manipulate as mani
import distribuicoes as dist
import numpy as np
from scipy import stats
from scipy.stats import norm, poisson, expon, kstest

# --- Main Execution ---

# Caminho relativo ao próprio script — funciona independente do diretório de execução
DATA_FILE = os.path.join(os.path.dirname(__file__), "entrada-lista-1.txt")
raw_data = mani.load_dataset(DATA_FILE)
 
raw_data.sort()

# --- Data Processing ---
sorted_data = sorted(raw_data)
filtered_data = mani.remove_moderate_outliers(sorted_data)
abs_frequency = mani.get_frequency(filtered_data)
cum_frequency = mani.get_cumulative_frequency(abs_frequency)

# --- Standardization (Normalization) ---
data_normalized = (filtered_data - np.mean(filtered_data)) / np.std(filtered_data)

# --- Statistical Analysis ---
data_mean = np.mean(data_normalized)
data_std = np.std(data_normalized)

# --- Goodness of Fit Test ---
distributions = ("uniform", "expo", "lognorm", "triang", "norm")

# Mapping to ensure distribution names match scipy.stats methods
dist_mapping = {
    "uniform": stats.uniform,
    "expo": stats.expon,
    "lognorm": stats.lognorm,
    "triang": stats.triang,
    "norm": stats.norm
}

print(f"{'Distribution':<12} | {'P-Value':<10} | {'KS Statistic':<15} | {'Result'}")
print("-" * 65)

for item in distributions:
    # 1. Get the scipy distribution object
    dist_object = dist_mapping[item]
    
    # 2. Fit the distribution to the data
    # This estimates the best parameters (shape, location, scale)
    params = dist_object.fit(data_normalized)
    
    # 3. Kolmogorov-Smirnov Test
    # Compares empirical data against the theoretical distribution
    ks_stat, p_value = stats.kstest(data_normalized, dist_object.cdf, args=params)
    
    # 4. Interpretation
    # Null Hypothesis (H0): Data follows the distribution. 
    # If p_value > 0.05, we fail to reject H0.
    fit_quality = "Good Fit" if p_value > 0.05 else "Poor Fit"
    
    print(f"{item:<12} | {p_value:.4e} | {ks_stat:.4f}          | {fit_quality}") 