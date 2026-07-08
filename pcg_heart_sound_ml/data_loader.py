import os
import glob
import librosa
import csv


def load_data(
    data_root="data",
    sample_rate=2000,
    max_samples=None
):
    """
    Load PCG signals and labels from PhysioNet 2016 dataset.

    Parameters
    ----------
    data_root : str
        Root directory containing training-a ... training-e folders
    sample_rate : int
        Target sampling rate for audio loading
    max_samples : int, optional
        Maximum number of samples to load

    Returns
    -------
    signals : list of np.ndarray
        List of PCG audio signals
    labels : list of int
        0 = Normal, 1 = Abnormal
    sr : int
        Sampling rate
    """

    signals = []
    labels = []

    # Search all REFERENCE.csv files recursively
    reference_files = glob.glob(
        os.path.join(data_root, "**", "REFERENCE.csv"),
        recursive=True
    )

    if len(reference_files) == 0:
        raise RuntimeError(
            f"No REFERENCE.csv files found in {data_root}. "
            "Check dataset path and folder structure."
        )

    for ref_file in reference_files:
        if max_samples is not None and len(signals) >= max_samples:
            break
            
        dir_path = os.path.dirname(ref_file)
        
        with open(ref_file, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if max_samples is not None and len(signals) >= max_samples:
                    break
                    
                if not row or len(row) < 2:
                    continue
                
                file_id = row[0].strip()
                label_val = row[1].strip()
                
                # Label mapping: -1 is Normal (0), 1 is Abnormal (1)
                if label_val == "-1":
                    label = 0
                elif label_val == "1":
                    label = 1
                else:
                    # Some files might have 0 for unsure, skip them
                    continue
                
                wav_file = os.path.join(dir_path, f"{file_id}.wav")
                
                if not os.path.exists(wav_file):
                    continue

                # Load audio
                try:
                    signal, sr = librosa.load(
                        wav_file,
                        sr=sample_rate,
                        mono=True
                    )
                    signals.append(signal)
                    labels.append(label)
                except Exception as e:
                    print(f"Error loading {wav_file}: {e}")
                    continue

    print(f"Loaded {len(signals)} PCG recordings")
    return signals, labels, sample_rate
