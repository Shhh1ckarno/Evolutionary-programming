# Лабораторная работа № 2. Задача коммивояжера

Вариант 11, группа Б24-517. Генетический алгоритм строит замкнутый маршрут через 15 городов. В проекте есть исходные данные, серия из 150 запусков и [отчет](REPORT.md).

## Установка и запуск

Нужен Python 3.12. Команды ниже выполняются из каталога `lab2`.

```bash
python -m pip install numpy matplotlib
python main.py solve --method ox_invert --budget 5000 --seed 2026
python run_experiments.py --runs 30 --budget 5000 --seed 2026
python -m unittest discover -s tests -v
```

Команда `solve` выводит длину и порядок посещения городов. Параметр `--method` принимает `ox_invert`, `repair_invert`, `ox_swap`, `repair_swap` и `random`. В серии запускаются все пять методов. Параметр `--out` задает каталог результатов.

## Входные данные

Исходный набор [cities.csv](data/cities.csv) уже включен. Тот же набор можно сгенерировать командой ниже.

```bash
python main.py generate --size 15 --seed 10101 --out data/cities.csv
```

Генератор выбирает 15 разных ячеек сетки 100 на 100 без возвращения. Номер ячейки делится на 100 с остатком, частное и остаток становятся координатами. Для другого экземпляра передайте `--cities` обеим командам запуска. CSV должен содержать столбцы `city,x,y` и от 15 до 25 городов с последовательными номерами от 1 и различными координатами. Точный контрольный расчет выполняется для наборов до 16 городов.

## Файлы

| Файл | Содержимое |
| --- | --- |
| [tsp.py](tsp.py) | Данные, проверка маршрута, евклидово расстояние, точный расчет Хелда - Карпа |
| [operators.py](operators.py), [algorithm.py](algorithm.py) | Генетические операторы, ГА и случайный поиск |
| [results/config.json](results/config.json) | Параметры, seed, контрольная сумма входного CSV, точный минимум |
| [results/runs.csv](results/runs.csv), [results/summary.csv](results/summary.csv) | Отдельные запуски и сводная статистика |
| [results/examples.csv](results/examples.csv) | Два допустимых и два недопустимых маршрута |
| [results/convergence.csv](results/convergence.csv), [график](results/convergence.png) | Статистика сходимости при одинаковых бюджетах |
| [results/best_route.csv](results/best_route.csv), [карта](results/best_route.png) | Лучший маршрут, длины участков и накопленная длина |
