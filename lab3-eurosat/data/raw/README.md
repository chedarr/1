# Сырые данные — Lab 3 (EuroSAT RGB)

**Статус:** в публикационном снимке присутствует распакованный набор EuroSAT RGB;
TFDS-кэш не включён.

## Источник

EuroSAT RGB: 27 000 снимков Sentinel-2, `(64, 64, 3)`, `uint8`, 10 классов.
Опубликован в Zenodo record 7711810.

- Источник: <https://zenodo.org/records/7711810>
- Архив: `EuroSAT_RGB.zip`
- Размер: 94 658 721 байт
- MD5: `f46e308c4d50d4bf32fedad2d3d62f3b`
- SHA-256: `B4F5B234ECB7D7FF9C6CDDB046543B4717C53FD6E9815BE6C0E80CC614F51B90`
- Лицензия: MIT (Zenodo); снимки Sentinel-2 — Copernicus Sentinel Data Terms.

## Ожидаемая структура

```text
data/raw/eurosat_rgb/EuroSAT_RGB.zip
data/raw/eurosat_rgb/EuroSAT_RGB/<Class>/<Class>_<n>.jpg
data/raw/eurosat_rgb/                 # TFDS-кэш, создаётся локально
```

В снимке присутствуют 27 000 JPG; TFDS-кэш в Git не добавляется.

## Воспроизведение

```powershell
# архив уже распакован в data/raw/eurosat_rgb/EuroSAT_RGB.zip
python scripts/prepare_tfds_local.py
python scripts/build_artifacts.py
python -m pytest tests -q
```

Если архив отсутствует, скачайте его из Zenodo и проверьте MD5/SHA-256
перед распаковкой. `scripts/download_eurosat.py` использует стандартный TFDS
downloader; при недоступности `madm.dfki.de` локальная распаковка через
`prepare_tfds_local.py` даёт тот же набор.

## Примечания

- Кэш TFDS в снимок не включён.
