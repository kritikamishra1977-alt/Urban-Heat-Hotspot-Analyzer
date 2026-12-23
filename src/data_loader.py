import rasterio


def load_raster(file_path):
    with rasterio.open(file_path) as src:
        data = src.read(1)
        transform = src.transform

    return data, transform