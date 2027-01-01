from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="gut_spirula_optim_ext",
    ext_modules=[
        CUDAExtension(
            name="gut_spirula_optim_ext",
            sources=["gut_spirula_optim_kernel.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
