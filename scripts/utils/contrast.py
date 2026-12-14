from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class RegressOutContrast(BaseEstimator, TransformerMixin):

    def __init__(self):
        pass

    def fit(self, X, y=None):
        self.n_sensors = X.shape[1] - 1

        # Separate MEG and contrast
        meg = X[:, :self.n_sensors]
        contrast = X[:, self.n_sensors]

        # Design matrix
        self.X_design_ = np.column_stack([
            np.ones(len(contrast)),
            contrast
        ])

        # Fit regression using TRAINING data only
        self.beta_ = np.linalg.lstsq(
            self.X_design_,
            meg,
            rcond=None
        )[0]

        return self

    def transform(self, X):

        # Separate MEG and contrast
        meg = X[:, :self.n_sensors]
        contrast = X[:, self.n_sensors]

        # Design matrix for these trials
        X_design = np.column_stack([
            np.ones(len(contrast)),
            contrast
        ])

        # Predicted MEG
        meg_hat = X_design @ self.beta_

        # Remove contrast-related activity
        meg_residuals = meg - meg_hat

        return meg_residuals

