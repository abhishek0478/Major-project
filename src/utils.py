
import os
import joblib
from pathlib import Path


def save_object(file_path, obj):
    """
    Save a Python object to the specified path.
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(obj, file_path)

    except Exception as e:
        raise Exception(f"Error while saving object: {e}")


def load_object(file_path):
    """
    Load a saved Python object.
    """
    try:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        return joblib.load(file_path)

    except Exception as e:
        raise Exception(f"Error while loading object: {e}")
