ijepa/
├── data.py                 # CIFAR-10, нормализация, аугментация, маски, nested subsets
├── models.py               # ViT, предиктор, I-JEPA, MAE, linear probe, supervised ViT
├── utils.py                # метрики коллапса, accuracy, чекпоинты, логгер
├── train_pretrain.py       # предобучение I-JEPA и MAE Pixel
├── train_probe.py          # оценка: --mode linear или --mode supervised
├── visualize.py            # графики, маски, реконструкции, соседи, JEPA-теплокарты, демо
├── configs/                # YAML-конфиги запусков
├── requirements.txt
└── README.md
