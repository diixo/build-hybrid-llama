# ADR-0021 · Учитываем ли мы зашумлённую букву дважды

S06, E0. Дополнительный опыт на замороженных весах, до измерений.
После [проверки внимания](0020-binding-attention.md) остаётся возможность,
что уже слабая связь с вопросом дополнительно подавлена переходом
между шагами. Проверяем **конечные ответы**. База `b2b8511`. Сравнение не меняет
веса, обучение или основной генератор.

## Основание

[Mercury, с. 3–4, §2.1](../../../sdlc/.arxiv/pdf/2506.17298v1.pdf#page=4)
описывает восстановление чистых данных из шума и приводит как пример
смесь нормированных обратных переходов. Это общая формула. В отчёте
не зафиксированы конкретные ядро Uniform, расписание и алгоритм
сэмплирования Mercury. Ниже проверяем следствие формулы для **нашего**
канала, используя уже проверенную на toy8
[поправку](../../tools/audit_ce_bridge.py) из
[перепроверки](../gptr-diffusion/RECHECK-2026-12-26.md).

Пусть $z$ — наблюдаемый токен, $x$ — чистый, $y$ — на шаге $s<t$,
$K$ — число допустимых ID. Наивная подстановка прогноза $r(x)$ в
[reverse_probs](../../diffusion/uniform.py) сначала усредняет
совместную вероятность $q_s(y|x)q_{t|s}(z|y)$ и нормирует после этого.
Если $r(x)$ уже оценивает распределение чистого токена с учётом $z$,
пример из статьи предлагает другой переход

$$
P(y|z)=\sum_x r(x)\frac{q_s(y|x)q_{t|s}(z|y)}{q_t(z|x)},\qquad
q_t(z|x)=(1-t)\mathbf1_{x=z}+t/K.
$$

Деление на $q_t(z|x)$ до смешивания эквивалентно вычитанию
$\log(1+K(1-t)/t)$ из логита текущего ID перед вызовом прежней функции.
При $t=1$ поправка нулевая, при $s=0$ итоговые вероятности равны $r$.
[Численный тест](../../tests/test_audit_ce_bridge.py) проверяет это
прямым суммированием. Сеть не получает $t$ явно, а добавочный штраф
за выбор меняет цель. Гипотеза о калибровке прогнозов остаётся открытой.

## Протокол

* База — [ADR-0015](0015-binding-choice.md). До запуска варианта
  сверяем архив, хеши, все генерации контроля, первые прогнозы и шум.
  Первичная группа — три CE с varied, вторая — те же три seed для
  CE с добавкой. Для каждой 5 потоков и 2 раздела, итого 60 сопоставлений.
* На CPU оставляем прежние 8 переходов, полное множество допустимых ID,
  размер тройки, слоты и поток случайных чисел. Единственное изменение
  при генерации — поправка в обеих позициях ответа на каждом шаге.
  Префикс без чистого ответа. На каждом новом вызове генерации для
  тройки начинаем снова с $t=1$. Окна после первого шага могут разойтись.
* Первичный критерий — больше полностью верных четвёрок (оба вопроса
  в обоих порядках с EOS) при каждом seed отдельно на common и held,
  без снижения числа правильных одиночных ответов там же. Дополнительно
  показать обе реплики, все восемь, повторы одинаковых ответов,
  число верных отдельных ответов и случаи выигрыша и потери целой пары.
  Если критерий не выполнен, основным остаётся прежний CE.
* Это исследованные комбинации. Изменения при одинаковом потоке
  случайных чисел не являются независимыми испытаниями. Положительный
  результат требует проверки на новых данных.

## Результаты

Условия зафиксированы в `a2905d3`. Проверены 60 пар запусков,
по 10 800 окон длины два на каждый способ генерации. Во всех случаях
совпали полные контрольные траектории ADR-0016, начальные ID, первые
прогнозы и первый случайный переход. [Журнал](../experiments/binding-bridge-v1/trials.jsonl)
содержит по девять состояний варианта. Каждая оценка верности требует
букву и EOS. Одинаковая пара вопросов на входе означает два вопроса
об одних фактах при одном порядке.

| На held, по трём seed | CE, контроль | CE, смесь | CE с добавкой, контроль | CE с добавкой, смесь |
|---|---:|---:|---:|---:|
| Один факт, из 540 | 530 | 519 | 518 | 508 |
| Два факта, отдельных верных из 3 240 | 1 482 | 1 463 | 1 378 | 1 333 |
| Одна из двух букв с EOS, из 3 240 | 2 967 | 2 929 | 2 758 | 2 668 |
| Одинаковые ответы, из 1 620 пар | 1 603 | 1 606 | 1 609 | 1 612 |
| Оба ответа верны, из 1 620 пар | 4 | 3 | 2 | 1 |
| Обе перестановки, из 810 четвёрок | 0 | 0 | 0 | 0 |
| Оба назначения, из 405 восьмёрок | 0 | 0 | 0 | 0 |

[По seed](../experiments/binding-bridge-v1/report.json) 17, 23 и 42
число успешных пар из 540 в CE изменилось с (0, 1, 3) до (0, 1, 2).
У CE с добавкой — с (1, 1, 0) до (0, 1, 0). Все четыре оставшиеся пары
были правильными и в контроле. Нет новых успехов. В common в каждом
из четырёх столбцов 0/540 пар, 0/270 четвёрок и 0/135 восьмёрок.
Отдельных правильных ответов о двух фактах в common было 528 и 518
из 1 080 соответственно для CE и CE с добавкой, стало 518 и 504.
Набор одиночных запросов в обоих разделах повторяется.

**Решение.** Оставляем прежнюю генерацию. Замена перехода не дала
выигрыша на этих шести моделях. Разница в одну пару на цель не
устанавливает общего превосходства одного способа. Это проверка
параметризации для CE в нашем Uniform. Модели Mercury не запускались,
сравнения с их качеством и скоростью нет. На первом шаге прогнозы
одинаковы по построению, поэтому эта поправка не может научить сеть
выбирать нужный факт уже на первом вызове.

## Воспроизведение

С прежними шестью весами на CPU и новым путём вывода выполнить

```powershell
python -B -m tools.audit_binding_bridge --workers 3 --output train_products/bridge-check
```

<details>
<summary>Проверка результатов по двум журналам и исходным фактам без загрузки весов</summary>

```python
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from diffusion.binding_control import comparison_data
from diffusion.sft import noomo_tokenizer

root = Path("docs/experiments")
def load(folder, expected):
    path = root / folder
    raw = (path/"report.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == expected
    meta = json.loads(raw)
    raw = (path/"trials.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == meta["trials_sha256"]
    trials = list(map(json.loads, raw.splitlines()))
    keyed = {(t["method"], t["seed"], t["split"], t["decode_seed"]): t["path"] for t in trials}
    assert len(keyed) == len(trials) == 60
    return meta, keyed

meta, alt = load("binding-bridge-v1",
    "892e68efd2b1fd2dabf420f1a8dabb571a530c246c17ee617fe9bb8f2053ee1a")
_, old = load("binding-observation-v1", meta["source_sha256"])
assert alt.keys() == old.keys()
_, evaluation = comparison_data(noomo_tokenizer())
totals = defaultdict(Counter)
for k, path in alt.items():
    rows, group = evaluation[k[2]]
    expected = group.batch.tokens[:, -2:].tolist()
    assert len(path) == len(old[k]) == 9 and path[:2] == old[k][:2]
    assert all(len(step) == len(rows) for step in path)
    pairs, fours, eights = (defaultdict(list) for _ in range(3))
    for i, r in enumerate(rows):
        if len(r.order) == 2:
            pairs[r.family, r.order, r.values].append(i)
            fours[tuple(sorted(zip(r.order, r.values)))].append(i)
            eights[r.family, tuple(sorted(r.values))].append(i)
    t = totals[k[:3]]
    a, b = ([x == y for x, y in zip(sample, expected, strict=True)]
            for sample in (old[k][-1], path[-1]))
    for success, name in [(a, "raw"), (b, "mixture")]:
        t[name, "single"] += sum(v for v, r in zip(success, rows) if len(r.order) == 1)
        t[name, "double"] += sum(v for v, r in zip(success, rows) if len(r.order) == 2)
        for n, field, groups in [(2, "two", pairs), (4, "four", fours), (8, "eight", eights)]:
            assert all(len(g) == n for g in groups.values())
            t[name, field] += sum(all(success[j] for j in g) for g in groups.values())
    for i, j in pairs.values():
        t["pairs", [["neither", "gained"], ["lost", "both"]][a[i] and a[j]][b[i] and b[j]]] += 1

assert len(totals) == 12
for run in meta["runs"]:
    for split, score in run["summary"].items():
        key = run["method"], run["seed"], split
        t = totals.pop(key)
        assert all(t[k, f] == score[k][f] for k, f in t)
        assert t["pairs", "gained"] == t["mixture", "four"] == 0
        print(key, t["raw", "two"], t["mixture", "two"])
assert not totals
```

</details>
