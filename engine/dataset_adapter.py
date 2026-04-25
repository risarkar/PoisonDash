import os
import zipfile
import tempfile
import shutil
import torch
from torch.utils.data import Dataset
from torchvision import transforms, datasets

class PoisonDashDataset(Dataset):
    """Efficiently loads images from disk only when requested."""
    def __init__(self, root_dir=None, transform=None, images=None, labels=None):
        if images is not None and labels is not None:
            # Pre-loaded tensors (used for poisoned dataset)
            self._images = images
            self._labels = labels
            self._len = len(images)
            self._use_base_dataset = False
        else:
            # Use ImageFolder to handle the folder/class/image structure
            self.base_dataset = datasets.ImageFolder(root=root_dir, transform=transform)
            self._len = len(self.base_dataset)
            self._use_base_dataset = True
        self.transform = transform
        self._images_cache = None

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        if self._use_base_dataset:
            image, label = self.base_dataset[idx]
            return image, label, idx
        else:
            return self._images[idx], self._labels[idx], idx

    @property
    def image_paths(self):
        if self._use_base_dataset:
            return [p[0] for p in self.base_dataset.samples]
        return [f"tensor_{i}" for i in range(len(self))]

    @property
    def labels(self):
        if self._use_base_dataset:
            return torch.tensor(self.base_dataset.targets)
        return self._labels

    @property
    def images(self):
        """Load all images into a tensor (cached). Only for base_dataset mode."""
        if self._use_base_dataset:
            if self._images_cache is None:
                imgs = [self[i][0] for i in range(len(self))]
                self._images_cache = torch.stack(imgs)
            return self._images_cache
        return self._images

class DatasetAdapter:
    """Handles unzipping and directory management with defensive error handling."""
    def __init__(self):
        self.temp_dir = None

    def adapt(self, input_data, target_size=(224, 224)):
        """
        Args:
            input_data: Streamlit UploadedFile or string path.
            target_size: Resize dimension.
        """
        # 1. Create a unique temporary directory
        self.temp_dir = tempfile.mkdtemp(prefix="poisondash_")
        
        # 2. Determine source and destination
        if hasattr(input_data, 'getbuffer'):
            # It's a Streamlit UploadedFile object
            zip_path = os.path.join(self.temp_dir, "uploaded_data.zip")
            with open(zip_path, "wb") as f:
                f.write(input_data.getbuffer())
        else:
            # It's already a string path (e.g. from a local file)
            zip_path = input_data

        # 3. Define and FORCIBLY create the extraction directory
        extract_path = os.path.join(self.temp_dir, "unzipped")
        if not os.path.exists(extract_path):
            os.makedirs(extract_path, exist_ok=True)

        # 4. Perform Extraction
        print(f"Extracting {zip_path} to {extract_path}...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
        except zipfile.BadZipFile:
            raise ValueError("The uploaded file is not a valid ZIP file.")
        except Exception as e:
            raise RuntimeError(f"Extraction failed: {e}")

        # 5. Sanity Check: Did the folder actually get populated?
        if not os.path.exists(extract_path) or len(os.listdir(extract_path)) == 0:
            raise RuntimeError(f"Extraction failed: The directory '{extract_path}' is empty.")

        # 6. Find the actual root (handling nested folders in ZIPs)
        actual_root = self._find_image_root(extract_path)
        if actual_root is None:
            raise ValueError("Invalid Dataset Structure. Ensure your ZIP contains subfolders for each class.")

        # 7. Define standard ImageNet preprocessing
        preprocess = transforms.Compose([
            transforms.Resize(target_size),
            transforms.CenterCrop(target_size),
            transforms.Grayscale(num_output_channels=3),  # handle grayscale datasets
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        print(f"Successfully adapted dataset. Root: {actual_root}")
        return PoisonDashDataset(root_dir=actual_root, transform=preprocess)

    def _find_image_root(self, path):
        """Finds the folder that contains the class subdirectories."""
        for root, dirs, files in os.walk(path):
            # If this directory has multiple subdirectories, it's likely our root
            if len(dirs) > 1:
                # Check if the first subdirectory contains actual image files
                first_subdir = os.path.join(root, dirs[0])
                if os.path.exists(first_subdir) and len(os.listdir(first_subdir)) > 0:
                    return root
        return None

    def cleanup(self):
        """Removes temporary files."""
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            print("Cleanup complete.")