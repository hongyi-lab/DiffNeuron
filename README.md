# DiffNeuron

Code for **DiffNeuron: Decoding Latent Differential Knowledge in Vision Foundation Models**.

DiffNeuron reads a small set of native neurons in a frozen vision backbone to detect changes (CD) and anomalies (AD):
1. Differential selectivity (DS) on a few labeled calibration examples fixes one operating layer per backbone. It also ranks the neurons of that layer for each dataset.
2. A neuron budget K\* is set from calibration AUROC.
3. At inference, the l2 distance between the reference and the observation over the K\* selected neurons gives a token score. A global threshold turns that score into a mask.

No parameters are trained.

## Setup

```bash
pip install -r requirements.txt
export DIFFNEURON_ROOT=/path/to/workdir      # holds data/, results/, cache/, models/
```

The backbones are loaded as follows.

| Backbone | Source | Environment variable |
|---|---|---|
| DINOv3-L | local clone of `facebookresearch/dinov3` with ViT-L/16 weights, loaded with `torch.hub.load(..., source="local")` | `DINOV3_REPO` (default `$DIFFNEURON_ROOT/models/dinov3`) |
| DINOv2-L | local clone of `facebookresearch/dinov2` | `DINOV2_REPO` (default `$DIFFNEURON_ROOT/models/dinov2`) |
| CLIP-L | `open_clip` `ViT-L-14-quickgelu`, OpenAI weights, downloaded automatically | none |

The baselines timed in Table 10 and the AdaptOVCD curve of Fig. 10 need their official code. The docstrings of `analysis/latency/time_baselines.py` and `analysis/adaptovcd/run_adaptovcd_robustness.py` list it.

## Data

Datasets are expected under `$DIFFNEURON_ROOT/data` in their released layouts. Each dataset is described in the paper and comes from its official source.

| Dataset | Folder |
|---|---|
| LEVIR-CD | `LEVIR-CD/{train,val,test}/{A,B,label}` |
| WHU-CD | `WHU-CD/{val,test}/{A,B,label}` |
| S2Looking | `S2Looking/{val,test}/{A,B,label}` |
| SECOND | `SECOND/{train,test}/{T1,T2,GT_CD,GT_T1,GT_T2}` |
| TSUNAMI | `PCD_TSUNAMI/TSUNAMI/{t0,t1,mask}` |
| VL-CMU-CD | `VL-CMU-CD/VL-CMU-CD-binary255/{train,test}/{t0,t1,mask}` |
| MVTec-AD | `MVTec-AD/<category>/{train,test,ground_truth}` |
| VisA | `VisA/` with `split_csv/1cls.csv` |
| Brain MRI, Liver CT, Retina OCT (BMAD) | `Brain/`, `Liver/`, `Retina_RESC/` |
| ShanghaiTech | `shanghaitech/testing/{frames,test_pixel_mask}` |
| DCASE 2025 Task 2 | `dcase2025t2/raw/` |
| ECG5000 | `ecg5000/ECG5000_{TRAIN,TEST}.txt` |

## Reproducing the paper

Run `main/run_visual.py` and `main/run_audio_ecg.py` first. Most other scripts reuse their activation caches in `results/main/cache`. Every script states its inputs, outputs and options in its docstring. Results are written to `$DIFFNEURON_ROOT/results/<folder>`.

| Paper item | Script |
|---|---|
| Operating layers, Eq. (4) | `main/layer_localization.py` |
| Table 1 (all CD rows except SECOND semantic change)<br>Table 2 (Brain MRI, Liver CT, Retina OCT, ShanghaiTech)<br>Table 3 (pretrained)<br>Table 4, Table 5 | `main/run_visual.py` |
| Table 2 (DCASE 2025, ECG5000) | `main/run_audio_ecg.py` |
| Table 1 (SECOND semantic change) | `sota/second_semantic/run_second.py` |
| Table 2 (MVTec-AD, VisA) | `sota/industrial/run_industrial.py` |
| Table 3 (randomly initialized backbones) | `main/run_random_init.py` |
| Selection stability (Fig. 7), shared neurons | `sharing/dump_membership.py`, `sharing/shared_neurons.py` |
| Table 6 | `sharing/table6_shared5.py` |
| Label budget (Fig. 8) | `analysis/label_budget.py` |
| Neuron budget (Fig. 9) | `main/run_visual.py` (the `ksweep` field of each resample) |
| Robustness (Figs. 10, 11) | `analysis/robustness.py`, `analysis/adaptovcd/run_adaptovcd_robustness.py` |
| Table 10 | `analysis/latency/dump_selections.py`, `time_ours.py`, `time_baselines.py`, `aggregate.py` |

Each run of calibration resamples writes the metrics of every resample (seed) to its JSON output, together with the mean and standard deviation over resamples. Scripts that need the neurons of a single resample take `--seed` (default 0). Plotting scripts are not included; the figures are drawn from these outputs.

The code for Tables 7, 8 and 9 will be released upon acceptance.

## Layout

```
main/        core pipeline: layer localization, visual and audio/ECG experiments, random-init controls
sota/        protocols of the comparison with published methods (MVTec-AD/VisA, SECOND semantic change)
sharing/     selection stability, shared neurons
analysis/    label budget, robustness, latency
```

## License

MIT, see [LICENSE](LICENSE).
