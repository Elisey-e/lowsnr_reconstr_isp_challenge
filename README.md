
# SIDD NAFNet + Burst Fusion (synthetic)

Пайплайн:
1) Берём GT из SIDD (sRGB).
2) Генерируем синтетический burst из 4 кадров с разными выдержками (по умолчанию `[1.0, 0.5, 0.5, 0.5]`) и шумом (Gaussian + опционально Poisson).
3) Нормализуем экспозицию кадров и делаем **необучаемый fusion** (mean/median/Huber/Tukey IRLS) **до нарезки на патчи**.
4) Обучаем single-frame модель **NAFNet** на задачу: `fused -> GT`.
5) Сохраняем пример burst/fusion для первого train-сэмпла в `fusion_res/` и статистики в `fusion_res/meta.txt`.
6) (Опционально) `test_fusion_nafnet.py` прогоняет Huber-fusion на первом train GT, затем инференс NAFNet из `runs/sidd_nafnet_fusion/` и кладёт всё в `ans/`.

---

## Структура проекта (ожидаемая)
```

.
├── train.py
├── dataset.py
├── augment.py
├── fusion.py
├── metrics.py
├── nafnet.py
├── baseline.json
├── train.json
├── runs/
│   └── sidd_nafnet_fusion/
│       ├── best.pt
│       └── last.pt
└── SIDD_Small_sRGB_Only/
└── Data/
├── <scene1>/
│   ├── GT_SRGB_*.PNG
│   └── NOISY_SRGB_*.PNG
└── ...

````

---

## Установка (локально)
Рекомендуется python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
````

---

## Конфиги

### `train.json`

Важное:

* `data_root`: путь до `SIDD_Small_sRGB_Only/Data`
* `train_split`: доля train
* `save_dir`: куда сохранять чекпойнты
* `tensorboard`: включить логгирование
* `device`: например `"cuda:0"` или `"cuda:1"`

### `baseline.json`

NAFNet конфиг (пример):

```json
{
  "model": {
    "name": "nafnet",
    "img_channel": 3,
    "width": 32,
    "middle_blk_num": 1,
    "enc_blk_nums": [1, 1, 1, 4],
    "dec_blk_nums": [1, 1, 1, 1],
    "drop_out_rate": 0.0
  }
}
```

---

## Обучение

```bash
python train.py
```

Артефакты:

* `runs/<save_dir>/best.pt`, `last.pt`
* tensorboard логи: `runs/<save_dir>/tb` (или `tb_dir` из `train.json`)
* пример fusion: `fusion_res/` (сохраняется при первом создании train dataset)

Запуск TensorBoard:

```bash
tensorboard --logdir runs
```

---

## Тест (fusion + NAFNet инференс на первом train GT)

Скрипт ожидает чекпойнты в:
`runs/sidd_nafnet_fusion/best.pt` или `runs/sidd_nafnet_fusion/last.pt`

```bash
python test_fusion_nafnet.py
```

Результаты:

* `ans/gt.png`
* `ans/frame_*.png` и `ans/frame_*_norm.png`
* `ans/fused_huber.png` + сравнения mean/median/tukey
* `ans/nafnet_out.png`
* `ans/absdiff_nafnet_vs_gt.png`
* `ans/stats.json`
* `ans/meta.txt`

---

## Замечания

* `n_best` сейчас выбирается по PSNR к GT (это нормально для синтетической отладки; для реального burst нужно заменить на no-reference scoring).
* Fusion запускается в `dataset.py` в момент preload (один раз), чтобы не тормозить эпохи.

