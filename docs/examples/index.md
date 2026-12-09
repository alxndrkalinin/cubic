# Examples

Open a notebook to read the code, inspect its saved results, or download the
`.ipynb` file.

| Notebook | What it covers |
| --- | --- |
| [2D resolution estimation](resolution_estimation_2d.ipynb) | Fourier ring correlation (FRC) and decorrelation analysis (DCR) on STED images |
| [3D resolution estimation](resolution_estimation_3d.ipynb) | Fourier shell correlation (FSC) and DCR on a confocal pollen stack |
| [FRC and FSC split comparison](split_comparison_frc_fsc.ipynb) | Checkerboard and binomial splitting for estimating resolution from a single image |
| [3D deconvolution iteration count](deconvolution_iterations_3d.ipynb) | Choosing when to stop Richardson–Lucy deconvolution using PSNR, SSIM, FSC, and DCR |
| [Wiener–Butterworth deconvolution](deconvolution_wb_backprojector_3d.ipynb) | Richardson–Lucy deconvolution with a Wiener–Butterworth back projector |
| [3D monolayer segmentation](segmentation_3d_monolayer.ipynb) | Segmenting nuclei and cell boundaries in a hiPSC monolayer |
| [3D feature extraction](feature_extraction_3d.ipynb) | Measuring labeled regions and comparing CPU and GPU results |

## Run the notebooks locally

```bash
git clone https://github.com/alxndrkalinin/cubic.git
cd cubic
python -m pip install ".[examples,plot]" nd2
cd examples/notebooks
jupyter notebook
```

For GPU execution on Linux, add one of the `cuda12` or `cuda13` extras to
the install command according to your NVIDIA driver. See the
[CUDA setup instructions][cuda-setup].

The notebooks download their datasets when you run them. See the
[dataset sources][data-sources] for microscopy and acquisition details.

[cuda-setup]: https://github.com/alxndrkalinin/cubic#installation
[data-sources]: https://github.com/alxndrkalinin/cubic/tree/main/examples/data
