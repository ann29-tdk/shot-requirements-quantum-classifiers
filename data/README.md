# Data

All data sets are public. Please download them from their sources and put them into this folder under the names below. The scripts read IDX files with or without the ending `.gz`. The Wisconsin diagnostic breast cancer data come with scikit-learn.

| Files | Source |
|---|---|
| `mnist/` with four IDX files | MNIST, http://yann.lecun.com/exdb/mnist/ |
| `fashion-mnist/` with four IDX files | Fashion-MNIST, https://github.com/zalandoresearch/fashion-mnist |
| `kmnist/` with four IDX files | KMNIST, http://codh.rois.ac.jp/kmnist/ |
| `breastmnist.npz`, `pneumoniamnist.npz`, 28 by 28 pixels | MedMNIST v2, https://medmnist.com |
| `fingerprint/`, 3.4 GB | recorded shots of IBM processors by Martina et al. (2022), licence CC BY 4.0, https://github.com/trianam/learningQuantumNoiseFingerprint |

The recorded shots are needed only for `ibm/recorded_shots`:

```
git clone --depth 1 https://github.com/trianam/learningQuantumNoiseFingerprint data/fingerprint
```

The MD5 sums are those of the files that we used. The KMNIST training files reached us in another packing, so they have no sum here.

| File | MD5 |
|---|---|
| `mnist/train-images-idx3-ubyte.gz` | f68b3c2dcbeaaa9fbdd348bbdeb94873 |
| `mnist/train-labels-idx1-ubyte.gz` | d53e105ee54ea40749a09fcbcd1e9432 |
| `mnist/t10k-images-idx3-ubyte.gz` | 9fb629c4189551a2d022fa330f9573f3 |
| `mnist/t10k-labels-idx1-ubyte.gz` | ec29112dd5afa0611ce80d1b7f02629c |
| `fashion-mnist/train-images-idx3-ubyte.gz` | 8d4fb7e6c68d591d4c3dfef9ec88bf0d |
| `fashion-mnist/train-labels-idx1-ubyte.gz` | 25c81989df183df01b3e8a0aad5dffbe |
| `fashion-mnist/t10k-images-idx3-ubyte.gz` | bef4ecab320f06d8554ea6380940ec79 |
| `fashion-mnist/t10k-labels-idx1-ubyte.gz` | bb300cfdad3c16e7a12a480ee83cd310 |
| `kmnist/t10k-images-idx3-ubyte.gz` | 5c965bf0a639b31b8f53240b1b52f4d7 |
| `kmnist/t10k-labels-idx1-ubyte.gz` | 7320c461ea6c1c855c0b718fb2a4b134 |
| `breastmnist.npz` | 750601b1f35ba3300ea97c75c52ff8f6 |
| `pneumoniamnist.npz` | 28209eda62fecd6e6a2d98b1501bb15f |
