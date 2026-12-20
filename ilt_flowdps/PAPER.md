# Paired ILT evaluation

The study compares RF/SFT, vanilla FlowDPS, independent Proxy-TV and SOCS-TV budgets, supervised U-Net, optional pixel-space BBDM and post-TV refinement. Nominal masks share one Proxy scorer. Source transfer freezes networks, optimizes with each source's K8 SOCS and evaluates with the corresponding Abbe model. Proxy and Abbe scores refer to different imaging models.

Use an activated Python >=3.10 environment with the repository packages installed, or invoke the entry from the repository root. Install the four packages under Hopkins, Hopkins_surrogate, ILT and ilt_flowdps with your existing dependency manager. SciPy >=1.9 supplies MILP/HiGHS. Optional BBDM needs einops, omegaconf and the official xuekt98/BBDM source at commit 02c3b13c9f9dfab0853e32123100680a0640c4ed. Pass its checkout with --bbdm-upstream. Source hashes are verified against ilt_flowdps/src/bbdm_ilt/upstream.json. This is a pixel-space adaptation, with an inference adapter only in this PR.

## Externally transferred weights

Create a fresh catalog containing these filenames and the SFT run's original run_config.json.

| Filename | Meaning |
|---|---|
| rf-pretrain-step035000.pt | RF source checkpoint, EMA |
| sft-late-tv-8x3-grad01-best-step024000.pt | SFT checkpoint, EMA |
| proxy-k8-cnn-default.pt | Optical checkpoint used for training |
| bbdm-base32-best-step211000.pt | Optional pixel BBDM checkpoint, EMA |
| run_config.json | SFT training configuration, split and optical contract |

These are the evaluated snapshot names. Other compatible snapshots can be supplied under those names. Identity, shape, training source, split and optical contracts remain validated. The filenames do not establish compatibility. Trusted BBDM training checkpoints contain optimizer/RNG state and use PyTorch full checkpoint loading.

Run python ilt_flowdps/prepare_catalog.py /path/to/catalog, adding --with-bbdm when present. The command creates manifest.csv exclusively and hashes the actual files. No weights or dataset images are added by this evaluation PR. The supervised checkpoint is supplied separately with --regression.

## Invocation

The default action checks inputs and models on CPU. Add --run to execute the specified budget. Device, batch and other resource choices follow the selected environment. The portable code has no power changes or intentional cooldown. Apply workstation protection in local launchers where required.

```bash
python ilt_flowdps/run_paper.py \
  --catalog /path/to/catalog --target-dir /path/to/layout/png \
  --teacher-dir /path/to/corrected_mask \
  --regression /path/to/supervised.pt --without-bbdm \
  --samples 5 --suites nominal transfer --device cuda:0

# Repeat the same command with --run to solve and score.
python ilt_flowdps/run_paper.py --catalog /path/to/catalog --analyze /path/to/solved-run
```

| CLI argument | Default | Purpose |
|---|---|---|
| --config | ilt_flowdps/configs/paper.json | Explicit study budgets |
| --catalog | ilt_flowdps/checkpoints/paper | External checkpoint catalog |
| --target-dir | data/layout/png | Full target ID set |
| --teacher-dir | unset | Optional teacher PNGs |
| --regression | supervised_baseline/models/unet_base32_best.pt | Supervised checkpoint |
| --unet | supervised_baseline/unet.py | Trusted model class |
| --regression-split | unset | Actual zero-based train/val/test JSON |
| --without-regression | false | Omit supervised baseline |
| --bbdm-upstream | external/BBDM | Verified official source |
| --without-bbdm | false | Omit BBDM and its weight requirement |
| --suites | nominal transfer | Selected study groups |
| --samples | 5 | Saved validation prefix, 0 selects all |
| --device | cuda:0 | One CPU or CUDA device |
| --allow-proxy-basis-mismatch | false | Explicit opt-in, actual/expected fingerprints recorded |
| --abbe-samples | 1 | Nominal Abbe audit prefix, 0 disables |
| --output | new timestamped directory | Solve destination |
| --run | false | Execute after preflight |
| --analyze | unset | CPU report from immutable solved outputs |

No independent test claim is inferred from the saved validation split. Supervised overlap stays unknown without its actual split. RF pretraining exclusion remains unverified.

## Budgets and selection

paper.json sets nominal TV budgets 24/33/60/100/150, SOCS-TV 24/60, U-Net and BBDM post-TV 0/24/60, BBDM NFE 1/2, SFT NFE 4/6/8/10 with 3 inner updates, and SFT8 post-TV 0/9/36. Transfer uses sources A [0.6,0.9], B [0.4,0.9], C [0.2,0.7], each with 24 optical gradients. Main flow_steps=8, inner_steps=3, save_every=10, trace_cuts=[60,100], shot_size=256, shot_timeout=30 seconds, bootstrap_repeats=10000, bootstrap_seed=42. Each budget uses an independent cosine/hardening schedule. Long-trajectory cuts retain their parent schedule in the method name.

8×3 means 8 network evaluations and 24 optical gradient updates. Candidate checks add optical forwards. Post-TV receives soft predictions, resets Adam and retains the raw endpoint as a candidate. The primary summary reports the last step. best_summary.csv reports each branch's own optimizer-IoU selection including step zero. Pair a mask's score and rectangle count from the same candidate.

## Reports

solutions.csv, saved hashes, run_config.json and solved.json define the completed solve. CPU analysis verifies hashes, writes per_sample.csv, summary.csv, best_summary.csv, paired confidence intervals, time-matched comparisons, trajectories and images. Nominal time matching uses per-layout last affordable steps of the longest Proxy-TV schedule. It does not retune the short-budget baseline. Optimization time excludes snapshot diagnostics, final scoring and cooldown. Bootstrap intervals are paired by layout and describe the selected cohort.

Contour mean distance is a symmetric distance between binary contour pixel sets. Shot Count uses nearest resizing to 256² and minimum overlapping axis-aligned rectangle cover. paper-valid corrects candidates spanning clear pixels. upstream-code retains published candidates for diagnostics. HiGHS replaces CBC. Only proven optima enter complete-cohort means. This is a writing complexity proxy. Geometry is simulation-grid screening. Attribution is in third_party/LithoGRPO_LICENSE.txt.

## Saved-mask perturbations and timing estimates

Set PYTHONPATH to ilt_flowdps/src, the repository root, Hopkins, Hopkins_surrogate and ILT, using the platform's path separator.

```bash
python -m ilt_flowdps.benchmark.perturb_masks --run /path/to/solved-run \
  --output /path/to/new-perturbations --proxy /path/to/proxy.pt
python -m ilt_flowdps.benchmark.estimate_timing --run /path/to/local-solved-run \
  --output /path/to/new-time-estimates
python -m ilt_flowdps.benchmark.score_shots --help
```

Perturbation parameters are --run and --output (required), --proxy (repository default optical checkpoint), --methods (sft-8x3, proxy-tv60, proxy-tv100, proxy-tv150, teacher), --threads (4). Omit teacher in --methods when unavailable. The nominal 1 nm grid is required. Every perturbation starts from the original hard mask. It removes four-connected islands below 100/400/1600 nm², checks eight-connected islands below 400, fills eight-connected holes below 400, combines removal/filling, applies periodic disk opening/closing/combined operations with radii 2/5/10 nm, Gaussian smoothing with sigma 1/2/3/5 nm and threshold 0.5, and erosion/dilation with radii 1/2/3 nm. Border-touching components are preserved in area cleanup. All masks and prints are retained. These are sensitivity probes without a calibrated writing process.

Timing estimation accepts --run and --output only. It requires the original workstation metadata local_pacing=true and idle_seconds=0.1. It subtracts scheduled waits from recorded solver time, retaining synchronization and system effects. It rejects unaudited inner-step configurations. Portable runs already record zero waiting and do not need this correction.

## CPU checks

```bash
python -m unittest discover -s ilt_flowdps/tests -v
```

Use CUDA_VISIBLE_DEVICES="" for these tests. The synthetic small study checks solve coverage, per-NFE snapshots, CPU reprints, independent post-TV budgets, source-specific Abbe scoring and report output. Real weights and target images are supplied separately.
