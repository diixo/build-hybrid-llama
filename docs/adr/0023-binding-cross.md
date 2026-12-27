# ADR-0023 · Начальные веса и обучающий шум

S06, E0, CPU. База `6adc2bb`. Протокол до шести новых пар запусков.
В [ADR-0022](0022-binding-routing.md) один seed задавал оба источника
случайности. Уже известны три диагональные ячейки. Лишь 17/17 прошла
оба критерия на уровне ячейки. Проверка устойчивости на всём квадрате
заведомо провалена. Цель нового опыта — определить, воспроизводится
ли успех при смене каждого фактора по отдельности.

## Фиксируем до запуска

| Seed начальных параметров / seed обучающих замен | 17 | 23 | 42 |
|---|---|---|---|
| 17 | Повтор | Новая пара | Новая пара |
| 23 | Новая пара | Повтор | Новая пара |
| 42 | Новая пара | Новая пара | Повтор |

1. В каждой ячейке сравнить CE и CE с обучением головы 0 блока 1
   при весе 1. Повторно загрузить и оценить шесть готовых моделей,
   с нуля обучить 12 остальных. Данные varied, 498 шагов, 36 примеров
   на шаг, микробатч 4, AdamW, FP32 и один поток CPU на процесс
   как в ADR-0022. Порядок блоков фиксирован. Во втором факторе
   меняется весь поток зашумления ответа, включая уровень шума.
2. Сверить с архивом SHA-256 расписания, начальных весов внутри
   строки, всех фактических входов и состояния генератора внутри
   столбца. Проверить конечные веса и все поля отчётов и журналов
   диагонали. При расхождениях не интерпретировать результат.
3. Обычная генерация без меток, восемь переходов, потоки 101–105.
   Сверить начальные окна с архивом. Повторить скрытие ключа вопроса,
   требовать попарного равенства первых логитов в позиции ответа,
   первых прогнозов и конечных окон. Учитывать EOS, обе перестановки
   и обмен значениями. Одиночные ответы повторяются в двух разделах.
4. Для каждой ячейки прежний первичный критерий требует строго больше
   точных четвёрок в common и held без потери одиночных ответов
   в каждом разделе. Дополнительный ориентир величины требует также
   не менее 9/90 и 27/270 четвёрок соответственно. Отдельно показать
   число успехов среди шести новых пар, восьмёрки и начальное внимание
   при прежнем пороге 0,00002. Не выбирать по результату голову, срок
   обучения или коэффициент. Не менять архитектуру и генерацию.

## Сравнение факторов

Основная описательная величина $d_{ij}$ — разность долей правильных
четвёрок с добавкой и без неё в held. Для common расчёт отдельный.
Пусть $i$ задаёт инициализацию, $j$ — обучающий шум. Для полного
квадрата с равными весами используем среднее $\mu$, отклонения
средних по строкам $r_i$ и столбцам $c_j$ и остаток $e_{ij}$.

$$
r_i=\bar d_{i\cdot}-\mu,\quad c_j=\bar d_{\cdot j}-\mu,\quad
e_{ij}=d_{ij}-\mu-r_i-c_j.
$$

Суммы остатков по каждой строке и столбцу равны нулю.
Поэтому попарные скалярные произведения трёх компонент равны нулю и

$$
\sum_{ij}(d_{ij}-\mu)^2 =
3\sum_i r_i^2 + 3\sum_j c_j^2 + \sum_{ij}e_{ij}^2.
$$

Доли определены только при ненулевой левой части. Смотрим на все
девять значений, включая нули и отрицательные разности. Отдельно
проверяем, сохраняется ли результат 17/17 вдоль строки и столбца.
Единица наблюдения — пара обучений. Одна пара на ячейку не позволяет
отделить взаимодействие от прочих отклонений от аддитивности.
Знакомые шаблоны и связанные потоки генерации не дают независимых
повторностей. Не оцениваем значимость, вероятность успеха на новом
seed или перенос на другие задачи. E2 и GPU остаются закрытыми.

## Наблюдения и решение

[Отчёт](../experiments/binding-cross-v1/report.json) и
[180 записей](../experiments/binding-cross-v1/trials.jsonl).
Протокол `59c8ef5`, раздельные потоки `a698ab7`, сравнение `86220ac`.
Из шести **новых** ячеек обе проверки прошла одна, 23/42.
С учётом ранее известной 17/17 таких ячеек две из девяти.
Во всех девяти контролях CE ноль точных четвёрок и восьмёрок.

В каждой ячейке после добавки указано число точных четвёрок
**common из 90 / held из 270**. Каждая требует правильную букву и
EOS в ответах на два вопроса в двух порядках фактов.

| Начальные веса / шум | 17 | 23 | 42 |
|---|---:|---:|---:|
| 17 | **88 / 263** | 0 / 0 | 0 / 0 |
| 23 | 0 / 0 | 0 / 0 | **85 / 258** |
| 42 | 0 / 0 | 0 / 0 | 0 / 0 |

Ни начальные веса 17, ни поток 17 не обеспечили успех при двух
заменах другого фактора. В 23/42 ни один из этих двух seed не равен
17. Это второй пример выбора по ключу на знакомом шаблоне. Число
успешных ячеек не оценивает вероятность успеха при новом запуске.

### Подробно по каждой паре

В каждой колонке слева контроль CE, справа CE с обучением позиции.
Одиночные ответы считаем один раз, остальные столбцы относятся к held.
Для восьмёрки дополнительно требуется обмен значениями между ключами.
Предпочтение засчитывается на первом вызове сразу для обоих вопросов.
Масса — средняя сумма весов двух полей в одной и той же голове.

| Веса/шум | Один факт /180 | Два факта /1080 | Пары /540 | Восьмёрки /135 | Предпочтения /540 | Масса |
|---|---:|---:|---:|---:|---:|---:|
| 17/17 | 178 → 178 | 493 → 1069 | 0 → 529 | 0 → 131 | 0 → 540 | 0,99433 → 0,98275 |
| 17/23 | 178 → 169 | 513 → 359 | 12 → 6 | 0 → 0 | 0 → 1 | 0,95976 → 0,11362 |
| 17/42 | 178 → 174 | 502 → 377 | 0 → 2 | 0 → 0 | 0 → 0 | 0,98572 → 0,10963 |
| 23/17 | 178 → 180 | 478 → 401 | 0 → 0 | 0 → 0 | 2 → 0 | 0,84464 → 0,13205 |
| 23/23 | 174 → 176 | 506 → 380 | 1 → 9 | 0 → 0 | 0 → 0 | 0,40401 → 0,10691 |
| 23/42 | 176 → 178 | 453 → 1062 | 0 → 522 | 0 → 126 | 0 → 540 | 0,99408 → 0,28534 |
| 42/17 | 178 → 176 | 464 → 244 | 1 → 0 | 0 → 0 | 0 → 0 | 0,92860 → 0,10313 |
| 42/23 | 178 → 174 | 463 → 165 | 0 → 0 | 0 → 0 | 0 → 0 | 0,44366 → 0,10079 |
| 42/42 | 178 → 176 | 483 → 371 | 3 → 2 | 0 → 0 | 0 → 0 | 0,99419 → 0,11039 |

В семи неуспешных ячейках меньше верных отдельных ответов на два
факта, чем у контроля. В пяти из девяти ухудшились также одиночные.
В 23/42 уже при первом прогнозе буквы верны в 267 из 270 четвёрок
без проверки EOS. После восьми переходов с учётом EOS осталось
258 точных четвёрок. Из них по семействам AB, CD и EF получили
84, 84 и 90 из 90. Во всех 12 960 сравнениях со скрытым вопросом
начальные и конечные прогнозы совпали попарно. Шесть диагональных
моделей и все 60 записей исходной диагонали совпали с ADR-0022.

### Разложение разности долей

| Раздел | Средняя разность | Доля суммы квадратов строк | Столбцов | Остатка | RMS остатка |
|---|---:|---:|---:|---:|---:|
| common | 0,21358 | 14,29% | 14,29% | 71,41% | 0,33773 |
| held | 0,21440 | 14,29% | 14,29% | 71,42% | 0,33901 |

Два ненулевых значения стоят в разных строках и столбцах. Поэтому
наборы средних по обеим осям совпадают с точностью до перестановки.
Равенство долей на этой таблице не доказывает одинакового влияния
факторов вне её. В held 71,42% суммы квадратов разностей относительно
среднего остаётся после вычитания двух отдельных эффектов. Это
описательная мера неаддитивности данной сетки. Без повторностей
она не подтверждает причинный механизм и не позволяет оценить
отдельную дисперсию взаимодействия.

Оставляем обучение позиции исследовательским вариантом.
[Отдельно проверили уменьшение шага AdamW](0024-binding-step.md).
[Источники и ревизии кода](../gptr-diffusion/OPTIMIZER-REVIEW-2026-12-27.md)
объясняют методику и ограничения переноса.

## Воспроизведение

В исходном окружении на CPU из корня проекта модели. Для обучения с
нуля нужна чистая копия. Команда обучения создаёт только отсутствующие
веса. Диагональ читается из `train_products/binding-routing-v1`,
остальные модели из `train_products/binding-cross-v1`. Проверка
диагонали требует точного численного совпадения с архивом
(Python 3.10.8, PyTorch 2.8.0+cu126 на CPU, tokenizers 0.22.2).

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B -m tools.cross_routing --workers 3 --fit-missing
python -B -m tools.cross_routing --workers 3 --output train_products/cross-check
```

## Проверка журналов

В каталоге модели можно пересчитать показатели обоих опытов без весов
и обучения. Порядок сумм квадратов в поле `ss` — строки, столбцы,
остаток. Из 240 записей отчётов ADR-0023 и ADR-0024 повторно оценены
30 контрольных записей. После проверки совпадения остаются 210
различных записей для 21 модели.

<details>
<summary>Проверка исходных токенов, скрытого вопроса и критериев</summary>

```python
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import json, math
from diffusion.binding_control import comparison_data, manifest
from diffusion.sft import TOKENIZER, noomo_tokenizer

def read(name, digest):
    path = Path("docs/experiments") / ("binding-" + name + "-v1")
    raw = (path/"report.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == digest
    meta = json.loads(raw)
    assert meta["data_sha256"] == manifest()
    assert meta["tokenizer_sha256"] == sha256(TOKENIZER.read_bytes()).hexdigest()
    raw = (path/"trials.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == meta["trials_sha256"]
    return meta, list(map(json.loads, raw.splitlines()))

base_hash = "31595aab8dcdeeea875d91130f586f9f8a309709b3a02c5da81c159965a77084"
base, orig = read("routing", base_hash)
cross, grid = read("cross", "cc1024464aff8ee1aa38d7b3d1fc351d7c349665daafa356bd70f8e8c1955b5a")
step, extra = read("step", "1cedcbd30b6e3c12f75a290840e3f0bec921396b1e96ff50bbeeb9a8b7ce3561")
assert cross["source_sha256"] == step["source_sha256"] == base_hash
assert (len(grid), len(extra)) == (180, 60)
_, data = comparison_data(noomo_tokenizer())
seeds = (17, 23, 42)
pairs = ((17, 23), (23, 42), (42, 17))

def key(r):
    return r["seed"], r.get("noise_seed", r["seed"]), r["method"], r.get("learning_rate", .001)

def by_key(rows, trial=False):
    return {key(r) + ((r["split"], r["decode_seed"]) if trial else ()): r for r in rows}

def verify(a, b, drop, expected):
    for trial, left, right in [(False, a[0]["runs"], b[0]["runs"]), (True, a[1], b[1])]:
        main, subset = by_key(left, trial), by_key(right, trial)
        assert len(main) == len(left) and len(subset) == len(right)
        shared = main.keys() & subset.keys()
        assert len(shared) == expected * (10 if trial else 1)
        for k in shared:
            assert {f: v for f, v in main[k].items() if f != drop} == subset[k]

verify((cross, grid), (base, orig), "noise_seed", 6)
verify((step, extra), (cross, grid), "learning_rate", 3)
models = by_key(cross["runs"] + step["runs"])
records = by_key(grid + extra, True)
assert set(models) == (set(product(seeds, seeds, ("ce", "ce_route"), (.001,))) |
                       {(i, j, "ce_route", .0003) for i, j in pairs})
assert len(records) == 210
for k, m in models.items():
    i, j, method, rate = k
    for f in ("initial_sha256", "schedule_sha256"):
        assert m[f] == models[i, i, "ce", .001][f]
    for f in ("inputs_sha256", "rng_sha256"):
        assert m[f] == models[j, j, "ce", .001][f]
    for split, (rows, group) in data.items():
        target = group.batch.tokens[:, -2:].tolist()
        edges, fours, eights = (defaultdict(list) for _ in range(3))
        for n, r in enumerate(rows):
            if len(r.order) == 2:
                edges[r.family, r.order, r.values].append(n)
                fours[tuple(sorted(zip(r.order, r.values)))].append(n)
                eights[r.family, tuple(sorted(r.values))].append(n)
        c, mass, routes = Counter(), [], 0
        for draw in range(101, 106):
            t = records[k + (split, draw)]
            assert t["noise"] == records[17, 17, "ce", .001, split, draw]["noise"]
            ok = [v == y for v, y in zip(t["sample"], target, strict=True)]
            c["single"] += sum(v for v, r in zip(ok, rows) if len(r.order) == 1)
            c["double"] += sum(v for v, r in zip(ok, rows) if len(r.order) == 2)
            for count, name, groups in [(2, "two", edges), (4, "four", fours), (8, "eight", eights)]:
                assert all(len(g) == count for g in groups.values())
                c[name] += sum(all(ok[n] for n in g) for g in groups.values())
                c[name+"_n"] += len(groups)
            for a, b in edges.values():
                assert target[a] != target[b]
                assert all(t[f][a] == t[f][b] for f in ("hidden_first", "hidden_sample"))
                pref = []
                for n in (a, b):
                    z = rows[n].order.index(rows[n].query)
                    w = t["attention"][n]
                    mass.append(sum(w))
                    pref.append(w[z] - w[1-z] > .00002)
                routes += all(pref)
        s = m["summary"][split]
        assert all(s["counts"][name] == value for name, value in c.items())
        assert s["routes"] == routes and math.isclose(s["mass"], math.fsum(mass)/len(mass))

def get(i, j, method, split, rate=.001):
    return models[i, j, method, rate]["summary"][split]["counts"]

for split, size in [("common", 90), ("held", 270)]:
    delta = [[get(i, j, "ce_route", split)["four"] - get(i, j, "ce", split)["four"]
              for j in seeds] for i in seeds]
    res = cross["analysis"][split]
    assert delta == res["delta"]
    total = sum(map(sum, delta))
    row = [3*sum(r)-total for r in delta]
    col = [3*sum(c)-total for c in zip(*delta)]
    err = [9*delta[a][b]-total-row[a]-col[b] for a, b in product(range(3), repeat=2)]
    ss = [3*sum(x*x for x in row), 3*sum(x*x for x in col), sum(x*x for x in err)]
    assert sum(ss) == sum((9*x-total)**2 for r in delta for x in r)
    assert all(math.isclose(s/(9*size)**2, v) for s, v in zip(ss, res["ss"], strict=True))
    assert res["shares"] == ([x/sum(ss) for x in ss] if sum(ss) else None)
    print(split, delta, res["shares"])

def passes(i, j, old, new, strong=False):
    for name in ("common", "held"):
        a, b = [get(i, j, m, name, lr) for m, lr in (old, new)]
        if b["single"] < a["single"] or b["four"] <= a["four"]:
            return False
        if strong and b["four"]*10 < b["four_n"]:
            return False
    return True

ce, high, low = ("ce", .001), ("ce_route", .001), ("ce_route", .0003)
for name in ("primary", "magnitude"):
    mask = [[passes(i, j, ce, high, name == "magnitude") for j in seeds] for i in seeds]
    assert mask == [[c[name] for c in r] for r in cross["analysis"]["cells"]]
    assert sum(sum(r) - r[a] for a, r in enumerate(mask)) == cross["analysis"]["new"][name]
difference = [get(i, j, "ce_route", "held", .0003)["four"] -
              get(i, j, "ce_route", "held")["four"] for i, j in pairs]
assert step["analysis"] == dict(held_delta=difference,
    lower=all(passes(i, j, high, low) for i, j in pairs),
    original=all(passes(i, j, low, high) for i, j in pairs))
print(cross["analysis"]["new"], step["analysis"])
```

</details>
