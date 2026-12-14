
import kagglehub
import shutil
from pathlib import Path

# Download the RetailRocket dataset
path = kagglehub.dataset_download("retailrocket/ecommerce-dataset")

print("Path to dataset files:", path)

# Copy the downloaded files into the project
destination = Path("data/raw/retailrocket")
destination.mkdir(parents=True, exist_ok=True)

for file in Path(path).rglob("*"):
    if file.is_file():
        shutil.copy2(file, destination / file.name)

print("Dataset copied to:", destination.resolve())
