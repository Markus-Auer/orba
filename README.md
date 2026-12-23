# ORBA – Origami Binding Site Analysis

ORBA is an interactive, source-available scientific software tool for analysing protein binding-site occupancy on DNA origami nanostructures in atomic force microscopy (AFM) images. It combines AI-assisted segmentation, automatic alignment and protein detection with interactive corrections and quantitative analysis.

## Analysis workflow

1. **Segmentation:** Identify individual DNA origami structures using SAM 2 or SAM 3.1. With SAM 3.1, a single representative structure can serve as an exemplar for detecting similar structures across the image. Missed, merged and unwanted detections can be corrected interactively.
2. **Alignment:** Align the structures to a common reference through rotation, reflection and translation. Ambiguous orientations can be inspected and corrected manually.
3. **Binding-site definition:** Place circular regions of interest (ROIs) on the consensus shape once per image. ORBA maps them back onto the individual structures.
4. **Protein detection and occupancy:** Detect proteins independently of the defined binding sites and assign them to sites based on ROI overlap. A protein is assigned to the site with the greatest positive ROI coverage (including ties) and to any additional site with more than 50% coverage. Sites with an assigned protein are classified as occupied. Protein detections can also be corrected manually.

ORBA additionally supports manual occupancy assessment and brightness-based scoring. Analyses are stored in SQLite projects, and results can be exported as CSV or JSON.

## Installation

ORBA requires Python 3.11 or newer and supports Windows and Linux. Clone this repository and run the following commands from its root directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[desktop]'
dnao-desktop
```

On Windows PowerShell, activate the environment using:

```powershell
.\.venv\Scripts\Activate.ps1
```

The desktop can be opened without a segmentation model by selecting **Continue without SAM**. To perform AI-assisted segmentation, configure one of the model backends below.

### Segmentation models

ORBA runs SAM inference in a separate service, either locally or on a remote workstation. Model checkpoints are not included in this repository and must be obtained separately.

#### SAM 2

SAM 2 supports automatic segmentation and point-based corrections on CPU or compatible CUDA devices.

1. Install PyTorch and torchvision using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
2. Install [SAM 2](https://github.com/facebookresearch/sam2). The revision used in the ORBA packaging configurations can be installed with:

   ```bash
   python -m pip install 'SAM-2 @ https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.zip'
   ```

3. Download a matching checkpoint, for example [SAM 2.1 Hiera Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt).
4. In ORBA's SAM Setup, select the checkpoint, its corresponding configuration (for the example above, `configs/sam2.1/sam2.1_hiera_l.yaml`), and the CPU or CUDA device.

#### SAM 3.1

SAM 3.1 supports exemplar-based segmentation and bounding-box-based corrections. Obtain its implementation, Python environment and model checkpoint independently. Native ORBA releases include the SAM2 runtime, and the ORBA source supports serving SAM3 from a separate Python environment. See the [third-party licensing notice](THIRD_PARTY_NOTICES.md) before obtaining SAM3.

A separate Python 3.12 environment, a CUDA-capable NVIDIA GPU with bfloat16 support and a compatible driver are required for local inference. The following configuration was validated on Ubuntu 22.04 and 24.04 under WSL2, using PyTorch 2.11.0 (CUDA 13.0), torchvision 0.26.0, Triton 3.6.0, NumPy 1.26.4 and OpenCV headless 4.11.0.86.

Run the following from the ORBA source checkout on Linux x86_64.

```bash
python3.12 -m venv .venv-sam3
source .venv-sam3/bin/activate
python -m pip install -r requirements-sam3-linux.txt
python -m pip install --no-build-isolation --no-deps . \
  'git+https://github.com/facebookresearch/sam3.git@31cb7e624e4fe95301b1be1d4e809111593d2e45'
python -m pip check
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

Request access to the [SAM 3.1 checkpoints](https://huggingface.co/facebook/sam3.1) under Meta's terms and obtain `sam3.1_multiplex.pt`. In ORBA's **SAM Setup**, select **Start SAM locally**, **SAM 3.1 Multiplex**, the checkpoint, and the Python executable in the new environment (`.venv-sam3/bin/python` on Linux or `Scripts/python.exe` in a separately provisioned native Windows environment).

For native Windows, consult the [SAM3 installation instructions](https://github.com/facebookresearch/sam3#installation) and [Windows Triton compatibility guidance](https://github.com/triton-lang/triton-windows) to select compatible Windows-specific CUDA and Triton wheels. Native Windows SAM3 inference has not been validated. A Windows or Linux desktop can also connect to the validated Linux environment over HTTP, including a WSL2 environment or remote GPU workstation.

To start the service independently in the activated SAM3 environment:

```bash
python -m orba.infrastructure.sam_server.cli --backend sam3 \
  --model-checkpoint /path/to/sam3.1_multiplex.pt --device cuda \
  --host 127.0.0.1 --port 8008
```

Select **Connect to existing server** in ORBA and enter `http://127.0.0.1:8008` or the accessible address of the remote service. For a remote workstation, use a tunnel or bind the service to its accessible network interface.

## Getting started

1. Open or create a project and register an AFM image (PNG, TIF or TIFF).
2. Run segmentation and inspect the resulting structures. For SAM 3.1, draw an exemplar around a representative structure before running segmentation.
3. Align the structures, generate the consensus shape and define the expected binding sites.
4. Enter the physical scan width in nanometres and run protein detection.
5. Run automatic occupancy analysis, inspect the assignments and export the results.

The built-in **Help** provides instructions for the individual workflow steps.

**Note:** ORBA analyses image intensities rather than calibrated AFM height values. Use suitable scan exports and provide the correct scan width for spatial measurements and protein detection.

## Packaging and development

Instructions for building standalone applications are available for [Windows](packaging/windows/README.md) and [Linux](packaging/linux/README.md). The native distribution configurations package the desktop and SAM2 runtime, with SAM3 supported through an independently provisioned environment or server. Native installers for this repository revision require rebuilding and validation.

To install the application with test dependencies and run the test suite:

```bash
python -m pip install -e '.[desktop,test]'
python -m pytest
```

Two recorded segmentation regression cases are skipped if their original research fixtures are unavailable.

## Publication and evaluation

ORBA accompanies the manuscript:

> Auer-Jammerbund, M., Plantosar, P., Rabbe, L., Keller, A. & Peharz, R. *Automated Analysis of Binding-Site Occupancy on DNA Origami Nanostructures in Atomic Force Microscopy Images.*

The evaluation scripts and associated study materials are maintained separately in the [ORBA evaluation repository](https://github.com/Markus-Auer/orba-evaluation).

Final publication and DOI details will be added when available.

## License and acknowledgements

ORBA-authored software and documentation are released under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE), to the extent the authors hold the necessary licensing rights. The license permits sharing and adaptation for non-commercial purposes under its terms, including attribution. Commercial use requiring permission under copyright or similar rights requires separate authorization from the relevant rights holders.

Third-party software, models, checkpoints and assets retain their respective license terms. ORBA acknowledges Meta's Segment Anything 2 and Segment Anything 3 models. SAM2 remains under the Apache License 2.0, and independently obtained SAM3 components remain subject to Meta's SAM License. See the [third-party licensing notice](THIRD_PARTY_NOTICES.md).
