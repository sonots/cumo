# Cumo on Windows (native)

Cumo builds and runs on Windows without WSL2, with a Ruby that is built with MSVC (mswin). This is new and has been tried on one PC only. For the setup with WSL2, see [windows-wsl2.md](windows-wsl2.md).

These steps were tested on Windows 11 with a GeForce RTX 5070 Ti Laptop GPU, NVIDIA driver 621.47, Visual Studio 2022 Build Tools 17.14, CUDA 13.5.1, rbmanager 0.3.0 from its releases page, and Ruby 4.0.10 and 4.1.0 (`x64-mswin64_140`).

Use v0.20.0 or later. Do not run v0.19.1 or older on Windows. They put arrays in managed memory, which the CPU must not touch there while the GPU is running.

## 1. Install the NVIDIA driver

CUDA 13.5 needs an R620 or later driver. The CUDA Toolkit for Windows does not include one.

## 2. Install Visual Studio 2022 Build Tools

Run this in PowerShell as administrator. Install it before CUDA.

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --override "--passive --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

## 3. Install the CUDA Toolkit

Run this in PowerShell as administrator.

```powershell
winget install --id Nvidia.CUDA -e --version 13.5 --source winget
```

Open a new terminal and check that `nvcc` is found. Cumo finds CUDA through the `nvcc` in `PATH`, so there is no other variable to set.

```powershell
nvcc --version
```

## 4. Install Ruby

[rbmanager](https://github.com/ruby/rbmanager) installs the mswin builds of Ruby and switches between them. Its command is `rb`.

```powershell
winget install --id Ruby.RubyInstallManager -e --source winget
```

Without winget, download `rb-x64.exe` from the [releases page](https://github.com/ruby/rbmanager/releases) and run `.\rb-x64.exe setup`.

Open a new terminal and install Ruby. `ruby -v` must show `x64-mswin64_140`.

```powershell
rb install 4.1.0
ruby -v
```

RubyInstaller is another build of Ruby (mingw), which `nvcc` does not support.

The mswin build of Ruby 4.1 is compiled with `clang-cl`, and extensions need it too. Run this in PowerShell as administrator to add it to the Build Tools. Ruby 4.0 does not need it.

```powershell
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe" modify --installPath "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools" --channelId VisualStudio.17.Release --add Microsoft.VisualStudio.Component.VC.Llvm.Clang --passive
```

If you use a coding agent such as Claude Code or Codex, `rb skill setup` teaches it to run Ruby and build gems on the PC. It needs rb 0.3.1 or later, which `rb version` shows.

## 5. Install Cumo

`rb msvc` runs a command with the environment of Visual Studio. Use it for everything that compiles. It may print `'vswhere.exe' is not recognized`, which is harmless.

```powershell
rb msvc gem install --no-document cumo
```

The build runs one compiler per thread of the CPU and takes several minutes. It compiles for the GPU that `nvidia-smi` reports.

To work on Cumo itself, build it in the repository instead.

```powershell
git clone https://github.com/sonots/cumo.git
cd cumo\ext\cumo
rb msvc ruby extconf.rb
rb msvc nmake
copy cumo.so ..\..\lib
```

## 6. Check that it works

```powershell
ruby -e "require 'cumo/narray'; p Cumo::SFloat.new(3, 4).seq.dot(Cumo::SFloat.new(4, 3).seq)"
```

```
Cumo::SFloat#shape=[3,3]
[[42, 48, 54], 
 [114, 136, 158], 
 [186, 224, 262]]
```

## Known limitations

- cuDNN has not been tried.
- Code that needs Numo and Cumo together needs Ruby 4.1. `numo-narray-alt` 0.12.1 does not compile with the Ruby 4.0 of mswin, and `numo-pocketfft` 0.8.0 with neither.
- With Ruby 4.0.10, `Timeout.timeout` around several Ractors often hangs, with or without Cumo. Ruby 4.1.0 does not have this problem.
