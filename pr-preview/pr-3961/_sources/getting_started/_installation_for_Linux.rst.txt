======================
Installation for Linux
======================

System requirements
===================

Latest Model Optimizer (``nvidia-modelopt``) currently has the following system requirements:

+-------------------------+-----------------------------+
| OS                      |  Linux                      |
+-------------------------+-----------------------------+
| Architecture            |  x86_64, aarch64 (SBSA)     |
+-------------------------+-----------------------------+
| Python                  |  >=3.11,<3.15               |
+-------------------------+-----------------------------+
| CUDA                    |  12.x, 13.x                 |
+-------------------------+-----------------------------+
| PyTorch                 |  >=2.10                     |
+-------------------------+-----------------------------+
| TensorRT-LLM (Optional) |  >=1.0                      |
+-------------------------+-----------------------------+
| Transformer Engine      |  >=2.0                      |
| (Optional)              |                             |
+-------------------------+-----------------------------+
| ONNX Runtime (Optional) | See CUDA notes below        |
+-------------------------+-----------------------------+
| TensorRT (Optional)     |  >=10.0                     |
+-------------------------+-----------------------------+

Environment setup
=================

.. tab:: Docker image (Recommended)

    To use Model Optimizer with full dependencies (e.g. TensorRT/TensorRT-LLM deployment), we recommend using the
    `TensorRT-LLM docker image <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags>`_,
    e.g., ``nvcr.io/nvidia/tensorrt-llm/release:<version>`` (Model Optimizer pre-installed).

    Make sure to upgrade Model Optimizer to the latest version using ``pip`` as described in the next section.

    If relevant, you would also need to setup appropriate environment variables for the TensorRT binaries as follows:

    .. code-block:: shell

        export PIP_CONSTRAINT=""
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:/usr/include:/usr/lib/x86_64-linux-gnu"

    You may need to install additional dependencies from the respective examples's `requirements.txt` file.

    **Alternative NVIDIA docker images**

    For PyTorch, you can also use `NVIDIA NGC PyTorch container <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch/tags>`_
    (``nvcr.io/nvidia/pytorch:<version>-py3``, Model Optimizer pre-installed)
    and for NVIDIA Megatron-Bridge or Megatron-LM framework, you can use the `NeMo container <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo/tags>`_
    (``nvcr.io/nvidia/nemo:<version>``, Model Optimizer pre-installed).
    Make sure to update the Model Optimizer to the latest version if not already.

    For ONNX / TensorRT use cases, you can also use the `TensorRT container <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt/tags>`_
    (``nvcr.io/nvidia/tensorrt:<version>-py3``), which provides superior performance to the PyTorch container.

    .. note::
        Before pulling and using the container images, please review their respective license terms.

.. tab:: Local environment (PIP / Conda)

    **Setting up a virtual environment**

    We recommend setting up a virtual environment if you don't have one already. Run the following
    command to set up and activate a ``conda`` virtual environment named ``modelopt`` with Python 3.12:

    .. code-block:: shell

        conda create -n modelopt python=3.12 pip
        conda activate modelopt

    (Optional) **Install desired PyTorch version**

    By default, the latest PyTorch version available on ``pip`` will
    be installed. If you want to install a specific PyTorch version for a specific CUDA version, please first
    follow the instructions to `install your desired PyTorch version <https://pytorch.org/get-started/locally/>`_.

    (Optional) **Install other NVIDIA dependencies**

    If you wish to use ModelOpt in conjunction with other NVIDIA libraries (e.g. TensorRT, TensorRT-LLM, Megatron-Bridge, Megatron-LM, Triton, etc.),
    please make sure to check the ease of installation of these libraries in a local environment. If you face any
    issues, we recommend using a docker image for a seamless experience. You may still choose to use other ModelOpt's
    features locally for example, quantizing a HuggingFace model and then use a docker image for deployment.

Install Model Optimizer
=======================

Model Optimizer will download and install additional third-party open source software projects. Review the license
terms of these open source projects before use.

If you build and use ModelOpt's docker image, you can skip this step as the image already contains ModelOpt and all
optional dependencies pre-installed.
If you use other suggested docker images, ModelOpt is pre-installed with some of the below optional dependencies.
Make sure to upgrade to the latest version of ModelOpt (with appropriate optional dependencies you need) using pip as shown below.

.. important::

    On Linux aarch64, if the environment already has ONNX Runtime, follow the
    :ref:`upgrade steps <Upgrade-ORT-Linux-aarch64>` first. For a CPU-only ONNX Runtime, use the
    :ref:`CPU-only alternative <CPU-Only-ORT-Linux-aarch64>` instead of ``[all]`` or ``[onnx]``.

.. code-block:: bash

    pip install -U "nvidia-modelopt[all]"

If you want to install only partial dependencies, please replace ``[all]`` with the desired
optional dependencies as described below.

**Identify correct partial dependencies**

Note that when installing ``nvidia-modelopt`` without any optional dependencies, only the ``modelopt.torch`` package
requirements are installed and other modules may not work without the appropriate optional
dependencies or ``[all]`` optional dependencies. Below is a list of optional dependencies that
need to be installed to correctly use the corresponding modules:

.. list-table::
    :widths: 30 30
    :header-rows: 1

    *   - Module
        - Optional dependencies
    *   - ``modelopt.onnx``
        - ``[onnx]``
    *   - ``modelopt.torch._deploy``
        - ``[onnx]``

Additionally, we support installing dependencies for following 3rd-party packages:

.. list-table::
    :widths: 30 30
    :header-rows: 1

    *   - Third-party package
        - Optional dependencies
    *   - Huggingface (``transformers``, ``diffusers``, etc.)
        - ``[hf]``

**CUDA specific dependencies**

* On Linux x86-64, ``nvidia-modelopt[onnx]`` installs ``cupy-cuda13x`` and ONNX Runtime GPU 1.30.x for CUDA 13. See the CUDA 12 alternative below if you need CUDA 12.

* On Linux aarch64, including WSL on Windows ARM64, ``nvidia-modelopt[onnx]`` installs ``cupy-cuda13x`` and ONNX Runtime GPU 1.32.x for CUDA 13. The ONNX Runtime wheel needs glibc 2.34 or later (e.g. Ubuntu 22.04). For native Windows ARM64, see :ref:`the Windows on Arm guide <Install-Page-Windows-ARM64>`.

ONNX Runtime GPU needs CUDA 13 and cuDNN 9 libraries; the default CUDA-enabled PyTorch wheels install
them. Without a usable GPU, ONNX Runtime falls back to the CPU.

.. _Upgrade-ORT-Linux-aarch64:

**Upgrading or switching ONNX Runtime on Linux aarch64**

Earlier ModelOpt releases installed the CPU-only ``onnxruntime`` package on Linux aarch64. It provides
the same Python module as ``onnxruntime-gpu``, and pip does not remove one when it installs the other.
Remove both packages before you upgrade an existing environment:

.. code-block:: bash

    pip uninstall -y onnxruntime onnxruntime-gpu
    pip install -U "nvidia-modelopt[onnx]"

Then run a small model on the GPU. ``get_available_providers()`` is not enough, because it lists
``CUDAExecutionProvider`` even when the CUDA libraries cannot be loaded. This check fails if ONNX
Runtime falls back to the CPU:

.. code-block:: bash

    python - <<'EOF'
    import numpy as np
    import onnx.parser
    import onnxruntime as ort

    ort.preload_dlls()  # Load the CUDA and cuDNN libraries installed by pip
    model = onnx.parser.parse_model(
        '<ir_version: 9, opset_import: ["": 17]>'
        "check (float[2,2] x) => (float[2,2] y) { y = MatMul(x, x) }"
    )
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CUDAExecutionProvider"]
    )
    assert "CUDAExecutionProvider" in session.get_providers(), "ONNX Runtime fell back to the CPU"
    session.disable_fallback()  # Fail instead of retrying on the CPU if the run fails
    print(session.run(None, {"x": np.eye(2, dtype=np.float32)})[0])
    EOF

.. _CPU-Only-ORT-Linux-aarch64:

**CPU-only alternative on Linux aarch64**

To use the CPU-only ONNX Runtime, e.g. with glibc older than 2.34, install the ONNX dependencies
explicitly instead of using ``[onnx]`` or ``[all]``, which require ``onnxruntime-gpu``. Use the same
commands to upgrade:

.. code-block:: bash

    pip uninstall -y onnxruntime onnxruntime-gpu
    pip install -U nvidia-modelopt
    pip install cppimport lief ml_dtypes "onnx-graphsurgeon>=0.6.1" "onnx~=1.21.0" \
        "onnxconverter-common~=1.16.0" onnxscript "onnxslim>=0.1.78" "polygraphy>=0.53.4" \
        "onnxruntime~=1.24.2"

Other extras, such as ``nvidia-modelopt[hf]``, can be installed as usual.

**CUDA 12.8 alternative on Linux x86-64**

The stable CUDA 12.8 ONNX Runtime Python wheel is currently 1.29.0. Start from a
Python environment with CUDA 12-compatible PyTorch, then install the base
ModelOpt package and its ONNX dependencies explicitly, because the default ``[onnx]``
extra requires ``cupy-cuda13x``. Use the Microsoft CUDA 12 package feed for the ONNX
Runtime wheel; the 1.29.0 wheel on PyPI uses CUDA 13.

.. code-block:: bash

    python -m pip install nvidia-modelopt
    python -m pip install cppimport cupy-cuda12x flatbuffers lief ml_dtypes \
        "onnx-graphsurgeon>=0.6.1" "onnx~=1.21.0" \
        "onnxconverter-common~=1.16.0" onnxscript \
        "onnxslim>=0.1.76" "polygraphy>=0.53.4"
    python -m pip install --no-deps \
        --index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/ \
        "onnxruntime-gpu==1.29.0"
    python -m pip check

This path needs CUDA 12.8 or later in the CUDA 12 series, cuDNN 9, and a compatible
NVIDIA driver. The CUDA version is a requirement of the quantization host, not of the
exported ONNX model.

**Accelerated Quantization with Triton Kernels**

ModelOpt includes optimized quantization kernels implemented with Triton language that accelerate quantization
operations by approximately 40% compared to the default implementation. These kernels are particularly
beneficial for :doc:`AWQ <../guides/_choosing_quant_methods>` and Quantization-aware Training (QAT) workflows.

The Triton-based kernels currently support the NVFP4 quantization format, with support for additional
formats coming in future releases. To use these accelerated kernels, you need:

* CUDA device with compute capability >= 8.9 (e.g. RTX 40 series, RTX 6000, NVIDIA L40 or later)
* Triton package installed: ``pip install triton``

No additional configuration is required - the optimized kernels are used automatically when available
for your hardware and quantization format.

Check installation
==================

.. tip::

    When you use ModelOpt's PyTorch quantization APIs for the first time, it will compile the fast quantization kernels
    using your installed torch and CUDA if available.
    This may take a few minutes but subsequent quantization calls will be much faster.
    To invoke the compilation and check if it is successful or pre-compile for docker builds, run the following command:

    .. code-block:: bash

        python -c "import modelopt.torch.quantization.extensions as ext; ext.precompile()"
