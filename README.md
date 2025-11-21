# WMF-Traffic

## Structure

```
WMF-Traffic/
├── main.py
├── models/
│   ├── __init__.py
│   ├── wmf_traffic.py
│   ├── mwd.py
│   ├── wtc.py
│   ├── tmamba.py
│   └── fpa.py
├── utils/
│   ├── __init__.py
│   ├── dataloader.py
│   └── metrics.py
└── data/
    └── README.md
```

## Components

- **MWD**: Multi-scale Wavelet Decomposition
- **WTC**: Wavelet Traffic Convolution
- **T-Mamba**: Traffic-aware Mamba
- **FPA**: Fourier Pattern Adjustment

## Usage

```bash
python main.py
```

