# A Quantization-Aware Frame-Pipelined FPGA Accelerator for Video Transformers

FPGA Spatial Encoder acceleration for ViViT Factorised Encoder, with CPU temporal processing and a 400-class output head. Submitted to ASP-DAC '27.

## Publication information

©2027 Copyright held by the owner/author(s).  
ACM ISBN 979-8-4007-2923-2/2027/01  
DOI: [10.1145/3840404.3857826](https://doi.org/10.1145/3840404.3857826)

## Selected implementation

The accelerator uses six pipeline instances, each composed of the four kernels below. The host application is in `host/`, and the U280 link configuration is in `configs/`.

| Paper term | Kernel symbol | Source |
|---|---|---|
| MSA-Attn | `mha_attention` | [hw/mha_attention/mha_attention.cpp](hw/mha_attention/mha_attention.cpp) |
| MSA-Proj | `mha_output_projection` | [hw/mha_output_projection/mha_output_projection.cpp](hw/mha_output_projection/mha_output_projection.cpp) |
| FFN1 | `FFN1` | [hw/ffn1/ffn1.cpp](hw/ffn1/ffn1.cpp) |
| FFN2 | `FFN2` | [hw/ffn2/ffn2.cpp](hw/ffn2/ffn2.cpp) |

[host/main.cpp](host/main.cpp) creates six CUs of each kernel type and schedules four stages per frame using OpenCL events. The spatial input is 16 x 197 x 768; CPU temporal processing uses 17 x 768 with 12 encoder blocks. [host/temporal_layer.cpp](host/temporal_layer.cpp) implements CPU temporal operations with OpenMP; the host worker applies the final 400-class projection.

MSA-Attn processes heads through QKV projection, QK/Softmax and SV, with Q/K in BRAM and transposed V storage. Token-sized FP32 normalization buffers accumulate max-abs values before INT8 quantization. MSA-Attn/Proj exchange an FP32 attention map and per-token max; FFN1/FFN2 exchange an FP32 GELU map and per-token max. These boundaries complete reductions across heads and output tiles. LayerNorm, Softmax and GELU nonlinear operations use FP32 in the kernels; FPGA GELU uses a tanh approximation.

Each pipeline's four stages share one dedicated HBM bank. [configs/u280_6_instances.cfg](configs/u280_6_instances.cfg) places pipelines 1–2 on SLR0, 3–4 on SLR1 and 5–6 on SLR2, using banks 0, 4, 8, 12, 16 and 20 respectively. The platform string is `xilinx_u280_gen3x16_xdma_1_202211_1`.

## Repository layout

```text
hw/          selected HLS kernels; HLS source and headers
host/        final host, CPU temporal encoder and support code
configs/     six-instance U280 link/SLR/HBM configuration
tb/          four standalone single-kernel OpenCL harnesses
params/      runtime parameters and tensor fixtures
archive/     historical implementations and experiments
reproduction/ workstation Scenic inference sources and provenance
MIGRATION.md source revisions, complete path map and exact content edits
```

## Inputs and software scope

The host consumes precomputed encoder-input tensors. A workstation Scenic snapshot containing raw-video preprocessing, embedding and FP32 inference sources is included under [reproduction/](reproduction/README.md).

`ViViT_Output` contains 400-dimensional FP32 logits produced by the Scenic/Flax/JAX ViViT software model. These are neither ground-truth labels nor Dynamic INT8 SW outputs. The program variable `label` holds software/golden logits.

The host pairs reference logits and encoder-block inputs by sample ID, reads the reference into `float label[400]`, and compares its argmax with that of `vivit_out[400]`. A match increments `success_cnt`. The printed success rate is the argmax agreement rate between the FPGA-accelerated application's output and the FP32 reference logits. For mismatches only, the host also computes MAE as `mean(abs(label[i] - vivit_out[i]))` across 400 logits.

<!--
The collected [Scenic inference sources](reproduction/README.md) compute FP32 logits and save prediction CSVs. The snapshot records origin `rickyC3/scenic-vivit`, base commit `8b3507090b52c182d5928103b7941415a8d5d8c8` and local modifications. Its historical log records restoration of `checkpoint_114001`.
-->

Reference logits and encoder-block inputs are exported using an external JAX model. The export script is located at /params/run_inference_batch_v4.py. It captures intermediate outputs between layers as well as the final model output.

The mapping between label and output num is provided in /params/kinetics_400_labels.

Model checkpoint source: [checkpoint](https://drive.google.com/drive/folders/14oV6RDzJcmj4frSy8MZwpSYwaepwpstp?usp=sharing)



Kinetics-400 Top-1 accuracy requires evaluation against ground-truth labels. The collected FP32 inference script includes prediction and accuracy-summary code. The host agreement rate measures agreement with FP32 logits.

The [follow-up workstation evidence](reproduction/README.md#follow-up-workstation-evidence) includes training configs, QWIX INT8 QAT code, historical training/checkpoint logs and a local paper draft reporting the Table 1 values.

## Parameters

`params/` contains 575 files: 537 runtime parameter files and 38 other tensor fixtures. The recorded checkout size is 1,100,334,775 bytes (approximately 1.10 GB).

## Build and run

Tool versions: Vitis 2023.2, Vivado 2023.2, and XRT 2023.2. Source dependencies include Vitis HLS headers, OpenCL/Xilinx host headers, POSIX facilities, and OpenMP.

The following Vitis project directories are external and are not included in this repository:

| External project | Corresponding repository sources |
|---|---|
| `spatial_v3_kernels` | `hw/` |
| `spatial_v3_system_hw_link` | `configs/` |
| `spatial_v3` | `host/` |

```sh
make -C spatial_v3_kernels/Hardware
make -C spatial_v3_system_hw_link/Hardware
make -C spatial_v3/Hardware
```

Author-provided run command, executed in the external Vitis project environment:

```sh
./spatial_v2/Hardware/host_6CU \
Xilinx \
xilinx_u280_gen3x16_xdma_base_1 \
../../spatial_v3_system_hw_link/Hardware/binary_container_1.xclbin
```

The three arguments are the OpenCL platform vendor (matched against `CL_PLATFORM_VENDOR`), the device/platform name (specifically matched against `CL_DEVICE_NAME`), and the xclbin file path loaded by the host, respectively.

The run command uses `xilinx_u280_gen3x16_xdma_base_1`; the link configuration uses `xilinx_u280_gen3x16_xdma_1_202211_1`. These are distinct supplied identifiers. The build uses `spatial_v3`, while the supplied executable path uses `spatial_v2`.

## Reported results

The following results are **as reported in the paper**. See [Inputs and software scope](#inputs-and-software-scope) for the distinction between the host's success rate and Top-1 accuracy.

| Kinetics-400 evaluation | Top-1 |
|---|---|
| FP32 | 71.33% |
| Static INT8 | 68.72% |
| Dynamic INT8 SW | 71.19% |
| Dynamic INT8 FPGA | 70.19% |

Six pipeline instances, 234.3 MHz, and 19.16 frame/s, as reported in the paper.

| U280 resource | Utilization |
|---|---|
| LUT | 50.48% |
| FF | 33.54% |
| DSP | 68.31% |
| BRAM | 68.61% |
| URAM | 54.38% |

### Table 3: Performance comparison with prior work and GPU baseline

The following values and reference numbers are reported in the paper.

| Metric | ViTA [8] | ME-ViT [7] | STTM [6] | GPU baseline | Ours |
|---|---|---|---|---|---|
| Platform | Zynq ZC7020 | Alveo U200 | Alveo U55C | NVIDIA GeForce RTX 5070 | Alveo U280 |
| Model family | Vision Transformers | Vision Transformers | Video Transformers | Video Transformers | Video Transformers |
| Model | ViT-B/16 | DeiT-B | ViViT-B + STTM | ViViT-FE Base | ViViT-FE Base |
| Input size | 224 × 224 | 224 × 224 | 16 × 224 × 224 | 16 × 224 × 224 | 16 × 224 × 224 |
| Tokens | 196 | 196 | 3136 | 3136 | 3136 |
| Dataset | ImageNet | ImageNet | N/A | Kinetics-400 | Kinetics-400 |
| Nominal workload (GOP) | 17.6 [3] | 17.6 [3] | 455.2 [1] | 284.4 [1] | 284.4 [1] |
| Precision | W8A8 | FXP/MP‡ | FP16 | W8A8 | W8A8 |
| Core power (W) | 0.88 | 6.5 | 27.4 | 29.56 | 31.57 |
| Frame/s | 2.75 | 11.99 | 11.22 | 16.86 | 19.16 |
| Equivalent throughput (GOp/s)† | 48.4 | 211.02 | 319.21 | 299.69 | 340.57 |

GOP denotes giga operations. ‡ FXP/MP denotes fixed-point/mixed-precision.

† Equivalent throughput is calculated as `frame/s × nominal workload` for image models and `frame/s × nominal workload / 16` for video models, where each video workload corresponds to a 16-frame clip. For STTM [6], 455.2 GOP denotes the nominal workload of the unmerged ViViT-B model [1]; tubelet merging reduces its actual executed workload.

Table 3 references (numbering follows the paper):

- [1] Anurag Arnab et al. 2021. ViViT: A Video Vision Transformer. ICCV, 6816–6826.
- [3] Kai Han et al. 2023. A Survey on Vision Transformer. IEEE Transactions on Pattern Analysis and Machine Intelligence 45(1), 87–110.
- [6] Hangyeol Kim and Joo-Young Kim. 2025. An Efficient FPGA Accelerator with Spatiotemporal Tubelet Merging for Video Transformers. A-SSCC, 85–87.
- [7] Kyle Marino, Pengmiao Zhang, and Viktor K. Prasanna. 2023. ME-ViT: A Single Load Memory-Efficient FPGA Accelerator for Vision Transformers. HiPC, 213–223.
- [8] Shashank Nag et al. 2023. ViTA: A Vision Transformer Inference Accelerator for Edge Applications. ISCAS, 1–5.

## Paper results and archive

| Paper item | Repository sources |
|---|---|
| Table 1 | Host, kernels, CPU temporal encoder and output head; Scenic inference and training sources |
| Table 2 | Six-instance host and U280 placement/HBM configuration |
| Table 3 | Comparison values, calculation formula and references above |
| Fig. 4 | Placement constraints in `configs/u280_6_instances.cfg` |

[archive/README.md](archive/README.md) explains retained versions. Historical Tcl, tests, configurations and data refer to their original project structure; they are not current build instructions.

## License

Original source code and repository documentation are licensed under the [MIT License](LICENSE), except where a file carries a separate license or third-party notice. The software copyright year is 2026; the paper's supplied publication copyright notice above remains 2027.

Xilinx-derived code retains its existing BSD-style license and copyright notices. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the notice and affected files. Preserve these notices when redistributing source or binaries.

The MIT grant does not cover model weights, checkpoints, datasets, input/output tensor fixtures (including data under `params/` and `archive/`), the published paper, or external vendor tools and libraries. Their applicable permissions must be obtained from their respective rights holders; this repository does not assign a new license to those materials.

## Citation

If this project helps your research, please cite the accompanying paper. This is a scholarly request, not an additional condition of the MIT License. Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{luo2027vivit,
  author = {Luo, Min-Hua and Wang, Yu-Li and Wang, Ding-Ting and Chen, Ruei-Jhuo and Huang, Chih-Tsun},
  title = {A Quantization-Aware Frame-Pipelined FPGA Accelerator for Video Transformers},
  booktitle = {ASP-DAC '27},
  year = {2027},
  isbn = {979-8-4007-2923-2},
  doi = {10.1145/3840404.3857826}
}
```

## Authors and contact

All authors are affiliated with National Tsing Hua University, Hsinchu, Taiwan.

| Author | Email |
|---|---|
| Min-Hua Luo | [janetjanet817@gapp.nthu.edu.tw](mailto:janetjanet817@gapp.nthu.edu.tw) |
| Yu-Li Wang | [yuli21128@gmail.com](mailto:yuli21128@gmail.com) |
| Ding-Ting Wang | [wdt20050802@gapp.nthu.edu.tw](mailto:wdt20050802@gapp.nthu.edu.tw) |
| Ruei-Jhuo Chen | [rezortchen@gmail.com](mailto:rezortchen@gmail.com) |
| Chih-Tsun Huang | [cthuang@cs.nthu.edu.tw](mailto:cthuang@cs.nthu.edu.tw) |

