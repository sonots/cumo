# Cumo on Windows (WSL2)

Cumo runs on Windows through WSL2. It also runs without WSL2, which is newer and less tested. See [windows-native.md](windows-native.md).

These steps were tested on Windows 11 with a GeForce RTX 5070 Ti Laptop GPU, NVIDIA driver 621.47, Ubuntu 26.04, CUDA 13.5.1, cuDNN 9.29.0 and Ruby 4.0.10.

Use the master branch or a release newer than v0.19.1. On WSL2 the CPU cannot touch managed memory while the GPU is running, and v0.19.1 and older sometimes do that.

## 1. Install the NVIDIA driver on Windows

Install the driver on Windows only. Do not install a Linux NVIDIA driver inside WSL2.

CUDA 13.5 needs an R620 or later driver. With an older one, code that is compiled at run time, such as `Cumo::CUDA::ElementwiseKernel`, fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

## 2. Install Ubuntu

Run this in PowerShell as administrator. Restart Windows if it asks you to.

```powershell
wsl --install -d Ubuntu-26.04
```

Run the rest inside Ubuntu. First check that the GPU is visible.

```bash
/usr/lib/wsl/lib/nvidia-smi
```

## 3. Install CUDA and cuDNN

```bash
sudo apt update
sudo apt install -y build-essential libssl-dev libreadline-dev zlib1g-dev libyaml-dev libffi-dev git curl
curl -fLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-13-5 cudnn9-cuda-13
```

Do not install the `cuda` or `cuda-drivers` package. They also pull in the Linux driver.

## 4. Install Ruby

```bash
git clone --depth 1 https://github.com/rbenv/ruby-build.git ~/ruby-build
~/ruby-build/bin/ruby-build 4.0.10 ~/rubies/4.0.10
```

## 5. Set the environment variables

Add these lines to `~/.bashrc` and open a new shell. `/usr/lib/wsl/lib` is where WSL2 puts `libcuda.so`.

```bash
export PATH="$HOME/rubies/4.0.10/bin:$PATH"
export CUDA_PATH=/usr/local/cuda
export PATH="$CUDA_PATH/bin:$PATH"
export CPATH="$CUDA_PATH/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_PATH/lib64:/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## 6. Build Cumo

Keep the repository in the Linux home directory. `/mnt/c` is slow.

Set `CUMO_NVCC_GENERATE_CODE` to the architecture of your GPU. The value below is for the GeForce RTX 50 series. See [Specify nvcc --generate-code options](../README.md#specify-nvcc---generate-code-options).

```bash
git clone https://github.com/sonots/cumo.git ~/cumo
cd ~/cumo
export CUMO_NVCC_GENERATE_CODE=arch=compute_120,code=sm_120
export MAKEFLAGS=-j8
bundle install
bundle exec rake compile
```

Lower the `-j` value if the build runs out of memory. WSL2 can use about half of the memory of the PC by default.

## 7. Check that it works

```bash
ruby -Ilib -e 'require "cumo/narray"; p Cumo::SFloat.new(3, 4).seq.dot(Cumo::SFloat.new(4, 3).seq)'
```

```
Cumo::SFloat#shape=[3,3]
[[42, 48, 54], 
 [114, 136, 158], 
 [186, 224, 262]]
```

## Known limitations

- Arrays that need more memory than the GPU has do not raise an `OutOfMemoryError`. Windows puts the rest in the memory of the PC, and the GPU works several times slower there. cumo frees what is no longer used before it lets that happen.
- An array can be used only on the GPU it was made on.
