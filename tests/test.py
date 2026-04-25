import sys
import os

# This allows us to import from the 'engine' folder when running from the root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from engine.dataset_adapter import DatasetAdapter
import torch

def test_pipeline():
    print("--- Starting Data Pipeline Test ---")
    
    # Create a dummy dataset structure for testing
    # In a real test, you'd point this to a real zip. 
    # For now, let's assume you have a folder named 'mock_data'
    # which has subfolders 'class_a' and 'class_b' with .jpg files.
    
    # If you don't have mock data, this will fail, which is fine.
    # It tells us we need to prepare a test ZIP.
    
    print("Note: This test requires a valid ZIP file containing class folders.")
    print("To run a real test, upload a small dataset ZIP to the app or create one here.")

if __name__ == "__main__":
    test_pipeline()