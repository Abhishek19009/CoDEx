<div align="center">
<h2>
<b>CoDEx</b>: Combining Domain Expertise for Spatial Generalization in Satellite Image Analysis 

<a href="https://imagine.enpc.fr/~abhishek.kuriyal/">Abhishek Kuriyal</a>&emsp;
<a href="https://elliotvincent.github.io/">Elliot Vincent</a>&emsp;
<a href="https://imagine.enpc.fr/~aubrym/">Mathieu Aubry</a>&emsp;
<a href="https://imagine.enpc.fr/~loic.landrieu/">Loic Landrieu</a>

<p></p>

</h2>
<center>
📄 <a href="https://arxiv.org/pdf/2504.19737">Paper</a>&emsp;
🔗 <a href="https://sites.google.com/view/codexearthvision/home">Webpage</a>&emsp;
</center>

<p></p>
</div>

This work was presented at :sparkles:**EarthVision CVPR Workshop 2025**:sparkles: and is an extension of [**Satellite Image Time Series Semantic Change Detection: Novel Architecture and Analysis of Domain Shift**](https://github.com/ElliotVincent/SitsSCD) [1].

## Installation & Instructions :gear:

### 1. Clone the repo

#### Recursive

```
git clone git@github.com:Abhishek19009/CoDEx.git
```

#### HTTPS

```
git clone https://github.com/Abhishek19009/CoDEx
```

### 2. Dataset Download

#### DynamicEarthNet & MUDS
Datasets DynamicEarthNet [2] and MUDS [3] can be downloaded using code below or following the links:
[DynamicEarthNet](https://drive.google.com/file/d/1cMP57SPQWYKMy8X60iK217C28RFBkd2z/view?usp=drive_link) (7.09G) and
[MUDS](https://drive.google.com/file/d/1RySuzHgQDSgHSw2cbriceY5gMqTsCs8I/view?usp=drive_link) (245M).


```bash
cd CoDEx
mkdir datasets
cd datasets
gdown 1RySuzHgQDSgHSw2cbriceY5gMqTsCs8I
unzip Muds.zip
gdown 1cMP57SPQWYKMy8X60iK217C28RFBkd2z
unzip DynamicEarthNet.zip
```

#### FMoW (via WILDS) [4, 5]
Download FMoW-WILDS (`fmow_v1.1`, ~54 GB) into `datasets/fmow/`:
```bash
pip install wilds
python -c "from wilds import get_dataset; get_dataset(dataset='fmow', root_dir='datasets/fmow', download=True)"
# Or manually extract fmow_v1.1.tar.gz into datasets/fmow/ (so rgb_metadata.csv and images/ exist).
```
A deterministic disjoint country split (`100` train / `50` val / `50` test countries) is created automatically on first run and cached to `datasets/fmow/fmow_country_splits.json` (or pass a custom `split_file`).

#### OSCD-3 ch. (Onera Satellite Change Detection, RGB) [6]
Download the official OSCD archives from [IEEE DataPort](https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection) (or via `torchgeo.datasets.OSCD(root='datasets/OSCD', download=True)`) and extract into `datasets/OSCD/`. Both the official IEEE DataPort / TorchGeo folder structure (`Onera Satellite Change Detection dataset - Images`, `Train Labels`, `Test Labels`) and flat `<city>/pair/img1.png, img2.png` + `cm/cm.png` RGB layouts are supported.

### 3. Create and activate virtual environment

```
conda create -n mmsits pytorch=2.0.1 torchvision=0.15.2 torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda activate mmsits
pip install -r requirements.txt
```
Implementation uses PyTorch, PyTorch Lightning and Hydra.

## Usage :rocket:

Training is split into two steps.

### Step 1: Training MultiHead MultiUTAE (CoDEx Stage 1)
This step involves training the multihead architecture with the learned domain affinity matrix for different datasets.

For DynamicEarthNet:
```bash
python train_multiutae.py dataset=dynamicearthnet experiment=codex_affinity
```

For MUDS:
```bash
python train_multiutae.py dataset=muds experiment=codex_muds
```

For FMoW (62-class classification, 3.1M-param MultiUTAE, 100 train domains):
```bash
python train_multiutae.py dataset=fmow experiment=codex_fmow
```

For OSCD-3 ch. (binary change detection, 14 train domains):
```bash
python train_multiutae.py dataset=oscd experiment=codex_oscd
```

### Step 2: Training Head Selector (CoDEx Stage 2: Domain Generalization Network)

The head selector can be trained using two methods:

#### Method 1: Preprocessing before Training (DynamicEarthNet & MUDS)

This method involves preparing the data beforehand, which reduces computational requirements during training. 
Transforms are applied during head selector training.

Prepare the dataset (patches, ground truth SITS mask, and multihead performance metrics such as mIoU and Accuracy as targets):

For DynamicEarthNet:

```bash
sh scripts/train_head_selector_de.sh
```

For MUDS:

```bash
sh scripts/train_head_selector_muds.sh
```

#### Method 2: Direct Training (DynamicEarthNet, MUDS, FMoW, OSCD-3 ch.)

This method skips offline feature caching and computes multihead performance metrics on the fly.

For DynamicEarthNet:
```bash
python train_head_selector.py dataset=dynamicearthnet experiment=codex_selector_de
```

For MUDS:
```bash
python train_head_selector.py dataset=muds experiment=codex_selector_muds
```

For FMoW:
```bash
python train_head_selector.py dataset=fmow experiment=codex_selector_fmow
```

For OSCD-3 ch.:
```bash
python train_head_selector.py dataset=oscd experiment=codex_selector_oscd
```

## Citing

```bibtex
@inproceedings{kuriyal2025codex,
  title={CoDEx: Combining Domain Expertise for Spatial Generalization in Satellite Image Analysis},
  author={Kuriyal, Abhishek and Vincent, Elliot and Aubry, Mathieu and Landrieu, Loic},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={2194--2203},
  year={2025}
}
```

## Bibliography

[1] Elliot Vincent et al. *Satellite image time series semantic change detection: Novel architecture and analysis of domain shift.* arXiv preprint arXiv:2407.07616, 2024.

[2] Aysim Toker et al. *DynamicEarthNet: Daily multi-spectral satellite dataset for semantic change segmentation.* In CVPR, pages 21158–21167, 2022.

[3] Adam Van Etten et al. *The multi-temporal urban development SpaceNet dataset (MUDS).* In CVPR, 2021.

[4] Gordon Christie et al. *Functional map of the world (FMoW).* In CVPR, 2018.

[5] Pang Wei Koh et al. *WILDS: A benchmark of in-the-wild distribution shifts.* In ICML, 2021.

[6] Rodrigo Caye Daudt et al. *Urban change detection for multispectral Earth observation using convolutional neural networks (OSCD).* In IGARSS, 2018.

[7] Huaxiu Yao et al. *Improving domain generalization with domain relations (D³G).* In ICLR, 2024.

[8] Vivien Sainte Fare Garnot et al. *Panoptic segmentation of satellite image time series with convolutional temporal attention networks (U-TAE).* In ICCV, pages 4872–4881, 2021.

