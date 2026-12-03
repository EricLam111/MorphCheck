# Five-Model GNN Deep Ensemble with Normalized Split Conformal Prediction

Standard split conformal prediction produces constant-width intervals that fail to widen on out-of-distribution geometries. We train a 5-model mesh GNN deep ensemble so ensemble standard deviation provides **Raw Uncertainty** that genuinely spikes on unfamiliar geometries, then calibrate it with normalized split conformal prediction on the **Calibration Set**.

## Considered Options

- **Single GNN with MC-Dropout**: Faster to train, but consistently underestimates epistemic uncertainty on out-of-distribution geometries.
- **Unnormalized split conformal**: Simpler math, but yields uniform error bars that cannot distinguish in-distribution edits from out-of-distribution extrapolations.
