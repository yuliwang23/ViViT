# Scenic ViViT sources

This directory contains Scenic ViViT inference and training sources collected from the workstation on 2026-11-14, together with source provenance, environment specifications and supporting records.

## Source provenance

| Item | Recorded value |
|---|---|
| Origin | https://github.com/rickyC3/scenic-vivit.git |
| Branch | `main` |
| Base commit | `8b3507090b52c182d5928103b7941415a8d5d8c8` |
| Source directory | `/user/undergraduate/rjchen25/scenic-vivit` |
| Local modifications | `scenic-vivit/source_git_status.txt` and `scenic-vivit/source_local_changes.patch` |

The snapshot includes local modifications beyond the base commit. The collected source files and Git records preserve the workstation version. Repository-local import edges are recorded in [dependency_manifest.json](scenic-vivit/dependency_manifest.json).

## Inference sources

| File under `scenic-vivit/` | Role |
|---|---|
| `scenic/projects/vivit/run_inference_batch_v3.py` | Video preprocessing, checkpoint loading, FP32 inference, prediction CSV and accuracy summary |
| `scenic/projects/vivit/run_inference_batch_v2.py` | Earlier inference implementation |
| `scenic/projects/vivit/model.py` | ViViT model and spatial/temporal encoders |
| `scenic/projects/vivit/configs/kinetics400/vivit_base_factorised_encoder.py` | Config imported by v2 |
| `scenic/projects/vivit/inf_log/inf_0309_2.log` | Historical checkpoint loading record |
| `environment.yml` | Recorded `vivit_4` environment specification |

v3 defines its config in `main()`. It uses `vivit_classification`, `factorized_encoder`, hidden size 768, 12 spatial layers and 12 temporal layers, 12 heads, MLP dimension 3072, token classification, 400 output classes and float32. Its default video input is 32 frames at 224 x 224, with patch size `(16, 16, 2)`. Temporal tubelet embedding yields 16 time positions. v3 computes logits through `flax_model.apply()`, applies softmax and writes prediction CSV output.

## Environment and checkpoint records

`environment.yml` records Python 3.12.12, JAX/jaxlib 0.9.0.1, Flax 0.12.3 and CUDA 12 JAX packages in the `vivit_4` environment.

The supplied inference log records loading `checkpoint_114001` from the historical `train/train_0301_5` directory and extracting parameters and model state. The model-zoo table in the upstream ViViT README lists the official Kinetics-400 ViViT-B/16x2 FE checkpoint reference.

## Follow-up workstation evidence

`workstation-followup/` contains selected files from the second workstation bundle. Source paths retain their workstation hierarchy beneath `user/`. The collection includes training configs, trainers, QWIX code, training/checkpoint logs and a local paper draft. The checksum manifest covers the retained files in their current form.

| Source | Contents |
|---|---|
| `scenic/train_lib/ricky_trainer.py` and `ricky_trainer_v2.py` | QWIX INT8 weight and activation rules enabled through `QT_type = QAT` |
| `scenic/projects/vivit/qwix_quantization.py` | Inference code with a QWIX import |
| `record/train_0309_1.log` | Historical checkpoint loading and training records |
| `scenic/projects/vivit/configs/` | Model and training configurations |
| `evidence/table1_reference.txt` | Excerpt reporting the paper's accuracy values and quantization methods |

Scenic source paths in this table are relative to `workstation-followup/user/undergraduate/rjchen25/scenic-vivit/`. The local paper draft is stored under `workstation-followup/user/undergraduate/wfching25/HIP_Fusion/paper/concise_report_20260928/asp_reference.txt`.

## Licensing

The initial snapshot retains its supplied [Apache-2.0 license](scenic-vivit/LICENSE), source headers and [SimCLR license](scenic-vivit/simclr/LICENSE). The follow-up Scenic tree retains its supplied [Apache-2.0 license](workstation-followup/user/undergraduate/rjchen25/scenic-vivit/LICENSE), [SimCLR license](workstation-followup/user/undergraduate/rjchen25/scenic-vivit/simclr/LICENSE) and file-specific notices. The paper draft retains its publication notices. Third-party terms are documented in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
