import numpy as np

def load_data(data_folder):
    """ Read and return the clean and noisy datasets

        Args:
            data_folder (str): Path from the current directory to that
                where the clean and noisy datasets are stored

        Returns:
            x_clean (list[np.ndarray]): Clean dataset attributes
            y_clean (list[np.ndarray]): Clean dataset labels
            x_noisy (list[np.ndarray]): Noisy dataset attributes
            y_noisy (list[np.ndarray]): Noisy dataset labels
    """
    xy_clean = np.loadtxt(data_folder +  "/clean_dataset.txt")
    xy_noisy = np.loadtxt(data_folder +  "/noisy_dataset.txt")

    x_clean = xy_clean[:, :-1]
    y_clean = xy_clean[:, -1].astype(int)

    x_noisy = xy_noisy[:, :-1]
    y_noisy = xy_noisy[:, -1].astype(int)

    return x_clean, y_clean, x_noisy, y_noisy