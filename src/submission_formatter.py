"""
Format extracted signals for competition submission
"""

import pandas as pd
from typing import Dict
import numpy as np


def format_submission(record_id: str, lead_signals: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Format extracted signals into submission format

    Submission format:
        id,value
        '{record_id}_{time_index}_{lead_name}',{amplitude}

    Args:
        record_id: ECG record ID
        lead_signals: Dictionary mapping lead names to signal arrays

    Returns:
        DataFrame with 'id' and 'value' columns
    """
    rows = []

    for lead_name, signal in lead_signals.items():
        for time_idx, amplitude in enumerate(signal):
            id_str = f"{record_id}_{time_idx}_{lead_name}"
            rows.append({'id': id_str, 'value': float(amplitude)})

    return pd.DataFrame(rows)


def save_submission(record_id: str, lead_signals: Dict[str, np.ndarray],
                   output_path: str):
    """
    Save extracted signals to CSV file in submission format

    Args:
        record_id: ECG record ID
        lead_signals: Dictionary mapping lead names to signal arrays
        output_path: Path to save CSV file
    """
    df = format_submission(record_id, lead_signals)
    df.to_csv(output_path, index=False)


def format_ground_truth(csv_path: str) -> pd.DataFrame:
    """
    Load and format ground truth CSV into same format as submission

    Args:
        csv_path: Path to ground truth CSV file

    Returns:
        DataFrame in submission format
    """
    # Read CSV with lead names as columns
    df = pd.read_csv(csv_path)

    # Get record ID from filename
    import os
    record_id = os.path.basename(csv_path).replace('.csv', '')

    rows = []

    for lead_name in df.columns:
        signal = df[lead_name].values

        for time_idx, amplitude in enumerate(signal):
            # Skip NaN values (leads not present)
            if pd.notna(amplitude):
                id_str = f"{record_id}_{time_idx}_{lead_name}"
                rows.append({'id': id_str, 'value': float(amplitude)})

    return pd.DataFrame(rows)
