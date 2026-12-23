from pathlib import Path
import tifffile
import numpy as np

# This Python file is inside the Data folder
data_folder = Path(__file__).parent

print("Data folder:", data_folder)
print("Files found:")

files = list(data_folder.glob("*.tif"))
files += list(data_folder.glob("*.tiff"))

print("Number of TIFF files:", len(files))

for file in files:
    print("\nReading:", file.name)

    try:
        data = tifffile.imread(str(file))

        print("Successfully read!")
        print("Raster shape:", data.shape)
        print("Data type:", data.dtype)
        print("First 20 raw values:")
        print(data.ravel()[:20])

        if data.ndim == 2:
            layer = data
        elif data.ndim == 3:
            layer = data[:, :, 0]
        else:
            continue

        print("\nFirst 5 rows and 5 columns:")
        print(layer[:5, :5])

    except Exception as error:
        print("Error reading TIFF:", error)