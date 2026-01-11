# LRU and LSTM Comparison

Project comparing the performance of LRU (Linear Recurrent Unit) and LSTM (Long Short-Term Memory) models on various sequential tasks. The project contains implementations of both models and a set of experiments investigating their abilities to remember long-term dependencies.

## Project Structure

- `lru_comparison/` - main project module
  - `modeling/` - LRU and LSTM model implementations and training/evaluation functions
  - `experiments/` - experimental scripts (exp1, exp2, exp3, exp4)
- `notebooks/` - Jupyter notebooks with analyses and experiments
- `reports/` - generated reports and figures
- `requirements.txt` - project dependencies

## Running Instructions

1. **Install dependencies:**

   ```bash
   make requirements
   ```

   or manually:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run experiments:**

   ```bash
   make run_exp2
   ```

   or manually:

   ```bash
   python -m lru_comparison.experiments.exp2_noise_free_and_noisy_sequences.run_experiment
   ```

   Similarly for other experiments.

3. **Run Jupyter Notebook:**

   ```bash
   make notebook
   ```
