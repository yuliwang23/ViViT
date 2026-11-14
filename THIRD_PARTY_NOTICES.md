# Third-party notices

## Scenic ViViT snapshot

`reproduction/scenic-vivit/` contains the supplied workstation snapshot from `https://github.com/rickyC3/scenic-vivit.git`, with base commit `8b3507090b52c182d5928103b7941415a8d5d8c8` and local modifications recorded in its provenance files. The supplied Apache License 2.0 is retained in [reproduction/scenic-vivit/LICENSE](reproduction/scenic-vivit/LICENSE). The supplied SimCLR license is retained in [reproduction/scenic-vivit/simclr/LICENSE](reproduction/scenic-vivit/simclr/LICENSE). File-specific copyright and license headers remain applicable. See [reproduction/README.md](reproduction/README.md) for collection scope and verification status.

## Follow-up workstation bundle

`reproduction/workstation-followup/` retains source paths, provenance and historical artifacts from the second supplied bundle. The Scenic subtree retains its [Apache License 2.0](reproduction/workstation-followup/user/undergraduate/rjchen25/scenic-vivit/LICENSE), [SimCLR license](reproduction/workstation-followup/user/undergraduate/rjchen25/scenic-vivit/simclr/LICENSE) and file-specific notices. The included paper draft retains its publication notices. Original rights-holder terms apply to those materials. Collection scope and unresolved provenance are documented in [reproduction/README.md](reproduction/README.md#follow-up-workstation-evidence).

## Xilinx source notices

The files listed below contain Xilinx copyright notices. Their existing notices remain in force; the project MIT License does not replace the license on the Xilinx portions. Original project contributions are covered by LICENSE.

The following notice is reproduced from host/main.cpp. Retain the original notices in each file, including any file-specific variations, and include applicable notices with binary distributions.

```text
Copyright (c) 2018, Xilinx, Inc.
All rights reserved.
Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software
without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Files with Xilinx notices

- `host/main.cpp`
- `host/help_functions.h`
- `host/help_functions.cpp`
- `archive/experimental/linear_qkv/host.cpp`
- `archive/experimental/linear_qkv/help_functions.h`
- `archive/experimental/linear_qkv/help_functions.cpp`
- `archive/experimental/linear_qkv_quantize/host_hbm.cpp`
- `archive/experimental/linear_qkv_quantize/host.cpp`
- `archive/experimental/testbench/linear_qkv_multihead/linear_qkv_test_host.cpp`
- `archive/legacy_versions/spatial_encoder/old_version/host_Q_head_debugV5.cpp`
- `archive/legacy_versions/spatial_encoder/old_version/host_Q_head_debugV4.cpp`
- `archive/legacy_versions/spatial_encoder/host_Q_head_debugV7.cpp`
- `archive/legacy_versions/spatial_encoder/host_Q_head_debugV6.cpp`
- `archive/legacy_versions/spatial_encoder/host_quant_debug_version.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_Q_head_debugV4_ori.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_Q_head_debugV3.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_Q_head_debugV2.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_quant_parallel_head_debugging.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_quant_parallel_head.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_quant.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host_optimized_v5.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/host.cpp`
- `archive/legacy_versions/spatial_encoder/deprecated/help_functions_deprecated.h`
- `archive/legacy_versions/spatial_encoder/deprecated/help_functions_deprecated.cpp`
- `archive/legacy_versions/residual/host_envs/host2.cpp`
- `archive/legacy_versions/residual/host_envs/host.cpp`
- `archive/legacy_versions/residual/host_envs/help_functions.h`
- `archive/legacy_versions/residual/host_envs/help_functions.cpp`
- `archive/experimental/testbench/layernorm/sw/host.cpp`
- `archive/experimental/layernorm/host_hbm.cpp`
- `archive/experimental/layernorm/host.cpp`
- `archive/experimental/attention/host.cpp`
- `archive/experimental/attention/flash_attention_host.cpp`
- `archive/experimental/linear_with_layernorm/host.cpp`
- `archive/experimental/mlp/host.cpp`
