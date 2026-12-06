libstrix License 1.0

Copyright (c) 2026 asf0. All rights reserved.

"The Software" means libstrix from version 0.3.0 on: its source code, which
is not published, and the components built from it that ship in the
strix-vllm Docker images (ghcr.io/asf0/strix-vllm) from version 0.3.0 on: the
Python packages strix and strix_vllm, the libraries _C.so and
libstrix_npu.so, and the kernels compiled into them. libstrix 0.1.0 and
0.2.0 and the images of those versions are not the Software: they are under
the GNU General Public License version 3 only (GPL-3.0-only), with their
source at https://github.com/asf0/libstrix. Third-party
software in the images, including vLLM (through the strix-vllm fork, under
Apache-2.0), PyTorch and ROCm, is not the Software and stays under its own
license. Files that carry an Apache-2.0 header stay under that license;
NOTICE lists them.

No right to the source code is granted. For the components in the images:

You may:
1. Run the Software as shipped in the image, for any purpose, personal or
   commercial, including serving models to others.
2. Copy and share the unmodified image, and build images on top of it, as
   long as the Software in it is unchanged and this license stays with it.
3. Publish benchmarks and results obtained with the Software.

You may not:
4. Copy, extract or reuse the Software or any part of it (source code,
   kernels, compiled code) outside the image, or include it in other
   software.
5. Modify, decompile, disassemble or reverse engineer the Software, except
   where applicable law allows it despite this term.
6. Remove or change this license or the copyright notices.

The Software is provided "as is", without warranty of any kind. The author
is not liable for any claim, damages or other liability arising from the
Software or its use. These terms end automatically for anyone who breaks
them. The author may grant other terms in writing.
