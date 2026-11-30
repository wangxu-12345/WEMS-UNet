# WEMS-UNet
The  steps are being organized.

### 1.Main Environments
 ## Installation

The WEMS-UNet experiments used Python 3.8.20, PyTorch 2.0.0, and CUDA 11.8 on an NVIDIA GeForce RTX 4090 D GPU. The instructions below use Ubuntu 22.04 as an example.

### Step 1. Install the CUDA Toolkit

If CUDA Toolkit 11.8 is already installed, skip this step. Otherwise, download the Linux runfile from the [NVIDIA CUDA 11.8 archive](https://developer.nvidia.com/cuda-11-8-0-download-archive) and install the toolkit in your home directory.

```bash
sh ./cuda_11.8.0_520.61.05_linux.run --silent --toolkit \
  --installpath="$HOME/cuda-11.8"
```

### Step 2. Set the CUDA paths

Add the following lines to `~/.bashrc`. If CUDA is installed elsewhere, set `CUDA_HOME` to the actual toolkit directory.

```bash
export CUDA_HOME="$HOME/cuda-11.8"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Run `source ~/.bashrc` to load these settings in the current terminal.

### Step 3. Check the CUDA compiler

```bash
nvcc --version
```

The output should report CUDA release 11.8.

### Step 4. Create the Python environment

Create a Conda environment and install the CUDA 11.8 builds of PyTorch and TorchVision.

```bash
conda create --name wems-unet python=3.8.20
conda activate wems-unet

python -m pip install torch==2.0.0 torchvision==0.15.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

### Step 5. Prepare the C++ compiler

Check that `gcc-11` and `g++-11` are available. If either is missing, install them on Ubuntu.

```bash
sudo apt-get install gcc-11 g++-11
```

### Step 6. Build Selective Scan

WEMS-UNet uses Triton and VMamba’s `selective_scan_cuda_oflex` extension. Build the extension in the same environment as PyTorch.

```bash
python -m pip install packaging ninja wheel

git clone --depth 1 https://github.com/MzeroMiko/VMamba.git
CC=gcc-11 CXX=g++-11 python -m pip install --no-build-isolation \
  ./VMamba/kernels/selective_scan
```

Check that PyTorch can access the GPU and that both modules can be imported.

```bash
python -c "import torch, triton, selective_scan_cuda_oflex; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)"
```

### Step 7. Install the Python dependencies

```bash
python -m pip install "numpy<2" scipy h5py pillow timm einops tqdm \
  matplotlib simpleitk scikit-learn thop ml-collections
```

### Step 8. Install MedPy for evaluation

The evaluation code uses MedPy for segmentation metrics. SimpleITK is installed in the previous step.

```bash
python -m pip install medpy==0.5.2
```

If NumPy, SciPy, and SimpleITK are already installed and dependency resolution causes problems, run `python -m pip install medpy==0.5.2 --no-deps`.

### Cloud GPU environments

If your GPU image already provides CUDA Toolkit 11.8, `gcc-11`, and `g++-11`, skip the toolkit and compiler installation steps. Run `nvcc --version` before building Selective Scan to confirm that the active toolkit is CUDA 11.8.








### 2.Prepare the pre_trained weights
  being organized. 





  
### 3.Prepare the dataset

Synapse datasets
For the Synapse dataset, you could follow [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet) to download the dataset, or you could download them from [Baidu](https://pan.baidu.com/share/init?surl=GMZE1KwODTnYLbsCspos9A&pwd=61w7).

After downloading the datasets, you are supposed to put them into './data/Synapse/', and the file format reference is as follows.

'./data/Synapse/'

                 lists

                       list_Synapse

                                    all.lst

                                    test_vol.txt

                                    train.txt

                  test_vol_h5

                             casexxxx.npy.h5
                  train_npz

                             casexxxx_slicexxx.npz
ISIC datasets
The ISIC17 and ISIC18 datasets, divided into a 7:3 ratio, can be found here.Baidu

After downloading the datasets, you are supposed to put them into './data/isic17/' and './data/isic18/', and the file format reference is as follows.

'./data/isic17/'

               train

                      images

                             .png
                       masks

                              .png
               val

                       images

                                .png
                        masks

                                .png
