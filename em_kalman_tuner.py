import numpy as np
import pandas as pd
from pykalman import KalmanFilter

def tune_kalman_filter(
    csv_file_path,
    transition_matrix,
    observation_matrix,
    q_form="full",
    r_form="full",
    q_mask=None,
    r_mask=None,
    n_iter=10,
):
    """
    Tunes the Kalman filter covariance matrices (Q and R) using the Expectation-Maximization (EM) algorithm.

    Args:
        csv_file_path (str): Path to the CSV file containing the measurement data.
        transition_matrix (np.ndarray): The state transition matrix (A).
        observation_matrix (np.ndarray): The observation matrix (H).
        q_form (str, optional): The form of the process noise covariance matrix (Q).
                                Can be "full", "diagonal", or "masked". Defaults to "full".
        r_form (str, optional): The form of the observation noise covariance matrix (R).
                                Can be "full", "diagonal", or "masked". Defaults to "full".
        q_mask (np.ndarray, optional): A mask for the Q matrix if q_form is "masked".
                                       Must have the same shape as Q. Defaults to None.
        r_mask (np.ndarray, optional): A mask for the R matrix if r_form is "masked".
                                       Must have the same shape as R. Defaults to None.
        n_iter (int, optional): The number of EM iterations to perform. Defaults to 10.

    Returns:
        tuple: A tuple containing the tuned Q and R matrices.
    """

    # Load the measurement data from the CSV file
    measurements = pd.read_csv(csv_file_path).values

    # Determine the dimensions of the state and observation spaces
    n_dim_state = transition_matrix.shape[0]
    n_dim_obs = observation_matrix.shape[0]

    # Create the KalmanFilter object
    kf = KalmanFilter(
        transition_matrices=transition_matrix,
        observation_matrices=observation_matrix,
        n_dim_state=n_dim_state,
        n_dim_obs=n_dim_obs,
    )

    # Use the EM algorithm to tune the covariance matrices
    kf = kf.em(
        measurements,
        n_iter=n_iter,
        em_vars=["observation_covariance", "transition_covariance"],
    )

    # Extract the tuned Q and R matrices
    q_tuned = kf.transition_covariance
    r_tuned = kf.observation_covariance

    # Apply the specified form to the Q matrix
    if q_form == "diagonal":
        q_tuned = np.diag(np.diag(q_tuned))
    elif q_form == "masked":
        if q_mask is None:
            raise ValueError("q_mask must be provided when q_form is 'masked'")
        q_tuned = q_tuned * q_mask

    # Apply the specified form to the R matrix
    if r_form == "diagonal":
        r_tuned = np.diag(np.diag(r_tuned))
    elif r_form == "masked":
        if r_mask is None:
            raise ValueError("r_mask must be provided when r_form is 'masked'")
        r_tuned = r_tuned * r_mask

    return q_tuned, r_tuned


if __name__ == "__main__":
    # --- Example Usage ---

    # 1. Define the path to your CSV data file
    #    This file should contain your measurement data, with each row being a measurement vector.
    #    For example:
    #    z1_1, z1_2, ...
    #    z2_1, z2_2, ...
    csv_path = "measurements.csv"  # <--- CHANGE THIS TO YOUR FILE PATH

    # Create a dummy CSV file for demonstration purposes
    # In a real scenario, you would use your own data.
    dummy_data = np.random.randn(100, 2)
    pd.DataFrame(dummy_data).to_csv(csv_path, index=False, header=False)


    # 2. Define your state transition matrix (A)
    #    This is a placeholder. Replace with your actual transition matrix.
    A = np.array([[1, 1], [0, 1]])

    # 3. Define your observation matrix (H)
    #    This is a placeholder. Replace with your actual observation matrix.
    H = np.array([[1, 0]])

    # 4. Choose the form for your covariance matrices
    #    Options: "full", "diagonal", "masked"
    q_form_choice = "full"
    r_form_choice = "full"

    # 5. (Optional) Define masks if you chose "masked"
    #    The mask should have the same shape as the covariance matrix.
    #    1s indicate that the corresponding element should be tuned, 0s indicate it should be zero.
    q_mask_example = np.array([[1, 1], [1, 1]])
    r_mask_example = np.array([[1]])


    # 6. Run the tuning function
    try:
        q_final, r_final = tune_kalman_filter(
            csv_file_path=csv_path,
            transition_matrix=A,
            observation_matrix=H,
            q_form=q_form_choice,
            r_form=r_form_choice,
            q_mask=q_mask_example,
            r_mask=r_mask_example,
            n_iter=10,
        )

        # 7. Print the results
        print("--- Tuned Kalman Filter Parameters ---")
        print("\nTuned Process Noise Covariance (Q):")
        print(q_final)
        print("\nTuned Observation Noise Covariance (R):")
        print(r_final)

    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found.")
        print("Please make sure the file exists and the path is correct.")
    except Exception as e:
        print(f"An error occurred: {e}")
