

import numpy as np
import pandas as pd
import statsmodels.api as sm

class KalmanTuner(sm.tsa.statespace.MLEModel):
    """
    A custom state-space model for tuning Kalman filter covariance matrices (Q and R)
    using Maximum Likelihood Estimation.
    """
    def __init__(self, measurements, transition_matrix, observation_matrix, q_form='full', r_form='full', q_mask=None, r_mask=None):
        super(KalmanTuner, self).__init__(measurements, k_states=transition_matrix.shape[0], k_posdef=transition_matrix.shape[0])

        self.n_dim_state = transition_matrix.shape[0]
        self.n_dim_obs = observation_matrix.shape[0]

        # --- Store configuration ---
        self.q_form = q_form
        self.r_form = r_form
        self.q_mask = q_mask
        self.r_mask = r_mask

        # --- Set fixed matrices ---
        self['transition'] = transition_matrix
        self['design'] = observation_matrix
        self['selection'] = np.eye(self.n_dim_state)

        # --- Determine parameterization for Q and R ---
        self._initialize_params()

    def _initialize_params(self):
        """Define the parameters to be estimated based on the form of Q and R."""
        self.param_map = {}
        param_count = 0

        # Q matrix parameters
        if self.q_form == 'diagonal':
            self.param_map['q_diag'] = np.arange(param_count, param_count + self.n_dim_state)
            param_count += self.n_dim_state
        elif self.q_form == 'masked':
            if self.q_mask is None: raise ValueError("q_mask must be provided for 'masked' form.")
            self.q_unmasked_indices = np.where(self.q_mask == 1)
            num_q_params = len(self.q_unmasked_indices[0])
            self.param_map['q_masked'] = np.arange(param_count, param_count + num_q_params)
            param_count += num_q_params
        else: # full
            num_q_params = self.n_dim_state * (self.n_dim_state + 1) // 2
            self.param_map['q_full'] = np.arange(param_count, param_count + num_q_params)
            param_count += num_q_params

        # R matrix parameters
        if self.r_form == 'diagonal':
            self.param_map['r_diag'] = np.arange(param_count, param_count + self.n_dim_obs)
            param_count += self.n_dim_obs
        elif self.r_form == 'masked':
            if self.r_mask is None: raise ValueError("r_mask must be provided for 'masked' form.")
            self.r_unmasked_indices = np.where(self.r_mask == 1)
            num_r_params = len(self.r_unmasked_indices[0])
            self.param_map['r_masked'] = np.arange(param_count, param_count + num_r_params)
            param_count += num_r_params
        else: # full
            num_r_params = self.n_dim_obs * (self.n_dim_obs + 1) // 2
            self.param_map['r_full'] = np.arange(param_count, param_count + num_r_params)
            param_count += num_r_params

        self._k_params = param_count

    @property
    def start_params(self):
        """Initial guess for the parameters."""
        # Start with small positive values for variances
        return np.full(self._k_params, 0.1)

    def update(self, params, **kwargs):
        """Update the state-space model with new parameters."""
        # Q matrix
        if self.q_form == 'diagonal':
            q_diag_params = params[self.param_map['q_diag']]
            self['state_cov'] = np.diag(q_diag_params**2) # ensure positivity
        elif self.q_form == 'masked':
            q_masked_params = params[self.param_map['q_masked']]
            q_matrix = np.zeros((self.n_dim_state, self.n_dim_state))
            q_matrix[self.q_unmasked_indices] = q_masked_params
            self['state_cov'] = q_matrix
        else: # full
            q_full_params = params[self.param_map['q_full']]
            self['state_cov', 0, 0] = q_full_params

        # R matrix
        if self.r_form == 'diagonal':
            r_diag_params = params[self.param_map['r_diag']]
            self['obs_cov'] = np.diag(r_diag_params**2) # ensure positivity
        elif self.r_form == 'masked':
            r_masked_params = params[self.param_map['r_masked']]
            r_matrix = np.zeros((self.n_dim_obs, self.n_dim_obs))
            r_matrix[self.r_unmasked_indices] = r_masked_params
            self['obs_cov'] = r_matrix
        else: # full
            r_full_params = params[self.param_map['r_full']]
            # We need to get the index of the start of the R params
            start_idx = self.param_map.get('q_diag', self.param_map.get('q_masked', self.param_map['q_full']))[-1] + 1
            self['obs_cov', 0, 0] = r_full_params

def tune_kalman_filter(csv_file_path, transition_matrix, observation_matrix, **kwargs):
    """
    Tunes the Kalman filter covariance matrices (Q and R) using MLE.

    Args:
        csv_file_path (str): Path to the CSV file containing the measurement data.
        transition_matrix (np.ndarray): The state transition matrix (A).
        observation_matrix (np.ndarray): The observation matrix (H).
        **kwargs: Arguments for q_form, r_form, q_mask, r_mask.

    Returns:
        tuple: A tuple containing the tuned Q and R matrices.
    """
    measurements = pd.read_csv(csv_file_path, header=None).values

    # Instantiate the model
    model = KalmanTuner(measurements, transition_matrix, observation_matrix, **kwargs)

    # Fit the model to find the optimal parameters
    results = model.fit(disp=0) # disp=0 suppresses convergence output

    # Extract the tuned matrices
    q_tuned = results.params_state_cov
    r_tuned = results.params_obs_cov

    return q_tuned, r_tuned

if __name__ == '__main__':
    # --- Example Usage ---

    # 1. Define the path to your CSV data file
    csv_path = 'measurements.csv'

    # Create a dummy CSV file for demonstration
    # State: [position, velocity], Observation: [position]
    np.random.seed(42)
    n_timesteps = 200
    true_q = np.array([[0.1, 0.05], [0.05, 0.2]])
    true_r = np.array([[1.5]])
    A = np.array([[1, 1], [0, 1]])
    H = np.array([[1, 0]])

    x = np.zeros((n_timesteps, 2))
    y = np.zeros((n_timesteps, 1))
    x[0] = np.array([0, 0.1])
    for t in range(1, n_timesteps):
        x[t] = A @ x[t-1] + np.random.multivariate_normal([0, 0], true_q)
        y[t] = H @ x[t] + np.random.multivariate_normal([0], true_r)
    pd.DataFrame(y).to_csv(csv_path, index=False, header=False)

    # 2. Define your known matrices
    A_known = np.array([[1, 1], [0, 1]])
    H_known = np.array([[1, 0]])

    # 3. Choose the form for your covariance matrices
    #    Options: 'full', 'diagonal', 'masked'
    q_form_choice = 'masked'
    r_form_choice = 'diagonal'

    # 4. (Optional) Define masks if you chose 'masked'
    #    Mask must be symmetric for covariance matrices.
    q_mask_example = np.array([[1, 1], [1, 1]])
    r_mask_example = np.array([[1]]) # Not used since r_form is 'diagonal'

    # 5. Run the tuning function
    try:
        q_final, r_final = tune_kalman_filter(
            csv_file_path=csv_path,
            transition_matrix=A_known,
            observation_matrix=H_known,
            q_form=q_form_choice,
            r_form=r_form_choice,
            q_mask=q_mask_example,
            r_mask=r_mask_example
        )

        # 6. Print the results
        print("---
 Tuned Kalman Filter Parameters ---")
        print("\nTrue Q:\n", true_q)
        print("\nTuned Q:\n", q_final)
        print("\nTrue R:\n", true_r)
        print("\nTuned R:\n", r_final)

    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

