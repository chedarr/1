# Сырые данные — Lab 2 (NASA ADAPT)

**Статус:** исходные файлы включены в публикационный снимок. Для локального
запуска используйте записи в этой директории; в проекте 16 экспериментов и
журнал испытаний.

## Источник

ADAPT (Advanced Diagnostics and Prognostics Testbed), NASA PCoE. В наборе
16 экспериментов: журнал испытаний в `Experiment_Log (1).xls` и текстовые
выгрузки телеметрии.

- Каталог источника: <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>
- Условия: NASA PCoE data policy; отдельный файл лицензии в исходном пакете не указан.

## Состав и контрольные суммы

| Файл | Байт | SHA-256 |
|---|---:|---|
| `Exp_304_comp3_pb.txt` | 137 868 | `55F212AABC05EA501E4B2C57FB4FE91243997BB241BEBD5BDEA59D7697A503A4` |
| `Exp_305_comp3_pb.txt` | 89 914 | `C43899F6486DA141B25D8C2417BC994EBED5699C3C5D97E55497D2DE2E782C3D` |
| `Exp_306_comp3_pb.txt` | 212 352 | `294B20582501B357122D3DDB9FFE696B89EEE8F77109A6660E2B5ACFF731E0BA` |
| `Exp_308_comp3_pb.txt` | 102 117 | `9F4C0946E5DB39C8742819B669B51B6394B01F6151C7BA37AD51B07EEC56C51A` |
| `Exp_309_comp3_pb.txt` | 222 232 | `B49CFC4F5997FA9ACC70A9E80A388820A1EDE20847324911AE644735C721EC82` |
| `Exp_310_comp3_pb.txt` | 111 273 | `D948CF8FBFED7CD7871887F78E731C40CA15A8A5404DABAF720D72F3F6D2861F` |
| `Exp_311_comp3_pb.txt` | 95 508 | `5E4CBB267409C65EA7EEB9CAF1131F6989A1C0A9BC2A0819555EBBE3D295E599` |
| `Exp_441_comp3_pb.txt` | 111 498 | `D7A5D90BAB1D505E8D709F48BE1A3829CA372068A090580A26E6B2B58B134926` |
| `Exp_442_comp3_pb.txt` | 104 955 | `1E2E196DB97AD9863A5189FD6197D6D8E37FCBEEEF925B74ACAF64098A5E7FBC` |
| `Exp_443_comp3_pb.txt` | 108 505 | `397752A2204B20AEB5539BA355D8FFD3F11D4CB9CE983AB518A323A97E049B9B` |
| `Exp_445_comp3_pb.txt` | 102 170 | `ADD07B70F76ADFB73614A6E03C028614B17E76E2A5BA061114165D368E88D2E1` |
| `Exp_447_comp3_pb.txt` | 105 671 | `7C458010D39FC18ABCD5249714ACC96BBC9161CF682951B533EE4464B2EAB5FB` |
| `Exp_449_comp3_pb.txt` | 80 737 | `584A49F42E66564BDECAE93BE56955A768BDF907E0FC2E821414DCAE67053304` |
| `Exp_450_comp3_pb.txt` | 97 139 | `2CBD039F631452BCD1A1D5479E80CD30BBA27100E5392A3A0759187AE2987BC0` |
| `Exp_451_comp3_pb.txt` | 79 671 | `028BA41D76AA2DB6A3F9AFE318D556608E3CE50A1E2667FB6548B43DDC81E6F8` |
| `Exp_452_comp3_pb.txt` | 100 216 | `13DCE6D7089A8CFE338A7F4E147D6A16C4DE41CB3D09D54D859C25681CD727DE` |
| `Experiment_Log (1).xls` | 23 040 | `28DB2A1BA15D19AA6F6009E3245AFD9CFB244E45C07F63FC5C21D7D49461EE84` |

## Воспроизведение

```powershell
python -m src.main_adapt
python -m pytest tests -q
```

Полный цикл: `python scripts/run_all.py`. Журнал испытаний читается из этой
директории; `FaultInject` используется как признак, а не как метка.

## Примечания

- Исходные файлы включены в публикационный снимок; в исходном Git они не
  отслеживались.
