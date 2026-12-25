# IRVB-Tomography

This repository contains Jupyter notebooks for tomography-related calculations.

## Notebooks

`art_sart_siddon45.ipynb` and `svd.ipynb` define detector positions and Gaussian emissivity images. `ptr2.ipynb` uses a synthetic emissivity image to demonstrate forward projection. The acquisition notebooks use camera CSV inputs.

## Viewing and running

GitHub can preview the notebooks. To run a notebook locally, open it in Jupyter Notebook or JupyterLab with a Python kernel. Review its imports, input paths, and parameters before execution; requirements and inputs may differ between notebooks. No environment manifest is included in the repository.

Open the notebooks from the repository directory so the kernel can import the
shared Python modules. In `svd.ipynb`, each geometry and its reconstruction can
be run independently in a fresh kernel. The examples start at cells 1, 13, 15,
and 17, counting from 1 in file order. The last example computes only the
leading 100 singular triplets used in its reconstructions.

## Camera CSV inputs

Set `folder` in the acquisition notebook to the directory with your CSV files.
The loader expects headerless 128 × 160 frames named with a numeric suffix such
as `_1.csv`. It sorts on that suffix, averages the first five frames, and
subtracts the same background from every frame. Later notebook cells use
acquisition-specific frame indices and physical parameters.

Use this example from the repository directory to try the loader with the
small synthetic fixture.

```python
from camera_data import load_camera_frames

files, background, delta_frames = load_camera_frames(
    "tests/fixtures/camera", frame_shape=(2, 3), background_count=2
)
```

Run the regression tests with `python -m unittest discover -s tests -v`.

## License

No license file is currently included.
