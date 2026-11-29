# NeuroAnchor

## Dual-stream patch-token alignment and retrieval-anchored image reconstruction from EEG signals

## Network architecture

![Network architecture](assets/network_architecture.png)

Two EEG streams with different inductive biases, a projection of the whole trial and a channel-attention network,
are each aligned contrastively with patch tokens from blocks 8 and 11 of a frozen OpenCLIP ViT-H/14 through local
adapters. At inference their cosine similarities are summed. For reconstruction, the fused similarity retrieves the
nearest training images; the similarity-weighted average of their CLIP embeddings conditions a frozen Stable Diffusion
2.1 unCLIP model, and a blurred blend of the same images, VAE-encoded and noised to an intermediate step, replaces the
initial noise. No generative component is trained.

## Requirements

Python 3.10+ and `pip install -r requirements.txt` (PyTorch, open_clip, diffusers, scikit-image, MNE).
Training fits on a single 6 GB GPU (activation checkpointing in the adapters); generation needs about 4 GB.

## Dataset

THINGS-EEG2 (Gifford et al., 2022), 10 participants, 16,540 training images (1,654 concepts, 4 repetitions) and
200 test images (200 further concepts, 80 repetitions). We use the preprocessed 250 Hz release, the 17
parieto-occipital channels and 0-700 ms after image onset.

Time axis: the EEG arrays of the public release start at image onset, while the stored time vector starts at
-200 ms. Selecting 0-700 ms with the time vector drops the first 200 ms of the response (96.5% to 61.5% top-1 on
sub-01). All code here selects samples 0-174 by index.

```
data/eeg/sub-XX/       train_avg.npy, test_avg.npy, test_single17.npy, train_img.npy, test_img.npy
data/images/           training_images/, test_images/ (THINGS-EEG2 image set)
data/sd21unclip/       Stable Diffusion 2.1 unCLIP fp16 weights (diffusers layout)
```

`python -m data.preprocess` downloads the EEG (Hugging Face `Haitao999/things-eeg`), builds the image caches
(`train_u8.npy`, `test_u8.npy`), the OpenCLIP ViT-H/14 embeddings and the 224 px ground-truth test images.
Set `NEUROANCHOR_DATA`, `NEUROANCHOR_OUT` and `NEUROANCHOR_SD` to use other locations.

## Usage

```bash
# one stream, three seeds; --gallery also stores the training-image gallery used for reconstruction
python train.py --sub 8 --stream proj --save_emb --gallery
python train.py --sub 8 --stream atm --save_emb --gallery

# retrieval-anchored reconstruction: choose k and T on validation images, then generate
python reconstruct.py fit --sub 8
python reconstruct.py validate --sub 8 --what strength
python reconstruct.py generate --sub 8
python analysis/metrics.py --dir outputs/recon/img_anchor_s90_sub08/avg --gt data/images/gt_test224

# control: each test image keeps its anchor but starts from the blend retrieved for another image
python reconstruct.py control --sub 8

# every experiment in the paper
bash scripts/run_all.sh

# figures and analyses from stored results
python analysis/retrieval.py --compare "proj,rpa_l11;atm,proj"
python analysis/channel_time.py
python make_figures.py qual
```

`reconstruct.py package` writes the anchors and blends of one subject (17 MB) so that generation can run on another
machine with `reconstruct.py generate --package <dir>`.

## Results

200-way zero-shot retrieval, mean over 10 subjects (re-implemented methods: 3 seeds each).

| Method | Trial-averaged top-1 | top-5 | Single-trial top-1 |
|---|---|---|---|
| RPA, published | 95.4 | 99.8 | - |
| RPA, reproduced | 95.9 | 99.8 | 21.63 |
| Projection stream | 96.3 | 99.9 | 22.38 |
| Channel-attention stream | 90.9 | 99.0 | 22.59 |
| NeuroAnchor (both streams fused) | 95.8 (seed 0) | 99.9 | **27.07** |

Fusing the two streams gains 4.2 pp single-trial top-1 over the better stream in 10 of 10 subjects; fusing two seeds
of the same stream gains 1.1-1.3 pp.

Reconstruction, all 200 test images (two-way identification in %; EffNet-B and SwAV are correlation distances).

| | PixCorr | SSIM | Alex(2) | Alex(5) | Incep | CLIP | EffNet-B | SwAV |
|---|---|---|---|---|---|---|---|---|
| ATM, subject 8, published | 0.160 | 0.345 | 77.6 | 86.6 | 73.4 | 78.6 | - | 0.582 |
| NeuroAnchor w/o low-level init., subject 8 | 0.096 | 0.307 | 74.6 | 85.6 | 76.8 | 75.9 | 0.851 | 0.550 |
| NeuroAnchor, shuffled blend (control), subject 8 | 0.106 | 0.427 | 70.6 | 81.6 | 74.6 | 76.2 | 0.858 | 0.542 |
| NeuroAnchor, subject 8 | 0.254 | 0.450 | 83.0 | 87.4 | 77.2 | 77.3 | 0.848 | 0.535 |
| NeuroAnchor, mean of 10 subjects | 0.230 | 0.450 | 81.9 | 86.2 | 74.3 | 77.5 | 0.854 | 0.530 |
| NeuroAnchor, single trial, mean of 10 | 0.148 | 0.454 | 68.3 | 71.0 | 59.6 | 62.9 | 0.933 | 0.611 |

The shuffled-blend control keeps each image's anchor but starts denoising from the blend retrieved for another
test image: PixCorr and AlexNet(2) fall to the level without initialisation, while SSIM stays high, so the PixCorr
gain depends on the EEG retrieval and most of the SSIM gain comes from the blurred initialisation itself.

Per-subject numbers are in `results/reconstruction/final/`. Reconstructions of different subjects were generated on
different GPUs with the same code, weights and seeds; diffusion sampling is not bitwise reproducible across GPUs.

## Repository layout

```
train.py              EEG streams + multi-depth patch-token adapters, gallery export
reconstruct.py        anchor fitting, validation of guidance and strength, generation, control, regression baseline
make_figures.py       reconstruction figures
model/                EEG encoders and image adapters
data/                 THINGS-EEG2 download, compact arrays, image caches
analysis/             reconstruction metrics, retrieval fusion and statistics, signal quality, channels and time
config/               training and reconstruction settings
results/              JSON results behind every table
figures/              paper figures
```

Result files keep the run tags used during the experiments: `proj` (projection stream, blocks 8+11), `atm`
(channel-attention stream), `nice` (temporal-spatial convolution only), `rpa_l11` (RPA reproduction, block 11),
`*_blur` (with the blur prior of UBP), `proj_windowXms` (training window 0-X ms).

## License

MIT
