# PeopleCounter

Подсчёт людей на RTSP-потоке. YOLO11 nano рисует боксы и считает тех, кто пересекает линию. Инференс по умолчанию идёт на CPU, чтобы работать на Intel Mac.

## Установка

Нужен Python 3.12. На Intel Mac ставьте только указанные версии: у PyTorch 2.3+ нет колёс под этот процессор, а Ultralytics на macOS рассчитан на NumPy 1.x.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Для публикации размеченного потока нужен `ffmpeg` в `PATH`.

## Запуск

`main.py` читает камеру, рисует боксы YOLO11 nano (`yolo11n.pt`) и считает людей, которые пересекают линию. Кадры можно отправить в выходной RTSP. Локальное окно включено (`SHOW_WINDOW = True` в начале файла).

Адрес камеры и адрес публикации заданы в начале `main.py`. Их можно переопределить флагами:

```bash
.venv/bin/python main.py \
  --source "rtsp://user:pass@camera:554/stream" \
  --publish "rtsp://user:pass@host:8554/cam-yolo"
```

Пустая строка `--publish ""` отключает публикацию.

| Флаг | По умолчанию | Смысл |
| --- | --- | --- |
| `--model` | `yolo11n.pt` | Веса детектора |
| `--imgsz` | `320` | Размер входа. Меньше — быстрее на CPU |
| `--conf` | `0.35` | Порог уверенности |
| `--device` | `cpu` | Устройство |
| `--publish-fps` | `12` | Частота публикуемого потока |

Линия подсчёта настраивается константами в `main.py`:

- `LINE_ORIENTATION` — `vertical` или `horizontal`
- `LINE_POSITION` — доля кадра от 0 до 1
- `ENTER_DOWNWARD` — какая сторона считается входом

Остановка: `Ctrl+C`. Если `SHOW_WINDOW = True`, окно закрывается клавишей `q`.
