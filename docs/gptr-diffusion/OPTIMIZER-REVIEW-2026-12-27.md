# S06 · что дают статьи и код для двух проверок

27 декабря 2026. Использовали локальную библиотеку, связи из PDF,
[очередь репозиториев](REPOSITORY-REVIEW.md) и отдельную сверку
исходников на указанных ревизиях. Код других проектов не исполняли.
Ссылки на статьи открывают локальные PDF. Ссылки на GitHub ведут
к конкретным строкам внешних реализаций.

## Как искали

В заголовках статей, прикреплённых к 3 383 адресам очереди, поиск
без учёта регистра по выражению
`optimizers?|optimisation|adamw|muon|learning rate` выделил одну
статью с пятью связанными адресами. У Bolatov и соавт. основной проект
указан в тексте и ссылках на с. 1–2. Ещё четыре адреса относятся к
библиотекам `pytorch_optimizer`, `torch-fidelity`, `diffusers` и
`lion-pytorch`. Это охват одного фильтра по названиям в очереди.
Другие исследования нашлись по полному тексту, ссылкам в PDF и README.
По всем 3 383 адресам исходный код ещё не проверен.

Для повторного поиска из корня проекта модели

```powershell
$lib = 'C:\git\sdlc\.arxiv'
python -B -m tools.arxiv_search --library $lib --id 2610.02128v1 "initialization seeds"
python -B -m tools.arxiv_search --library $lib --id 2604.13413v2 "variance decomposition" seed
python -B -m tools.arxiv_search --library $lib --repo armanbolatov/diffusion-baselines
python -B -m tools.arxiv_search --library $lib --repo Lemon-cmd/Associative-Memory-and-Language-Diffusion
```

## Начальные веса и зашумление

[Kumar и Deb, с. 33](../../../sdlc/.arxiv/pdf/2610.02128v1.pdf#page=33)
используют отдельные генераторы для согласования минибатчей, времени и
искажений. Инициализации у разных архитектур в статье различаются.
В [ADR-0023](../adr/0023-binding-cross.md) одна архитектура. Сверяем
одинаковые начальные веса по строке и все зашумлённые входы по столбцу.
В тексте и аннотациях PDF и в локальном реестре авторский код не нашли.

[Fang и соавт., с. 8–9](../../../sdlc/.arxiv/pdf/2604.13413v2.pdf#page=8)
и [с. 22, табл. 16](../../../sdlc/.arxiv/pdf/2604.13413v2.pdf#page=22)
отдельно разбирают остаток после вычитания двух главных эффектов
в таблице 3 × 3. В статье меняются параметры вывода CFG и число шагов.
Их среднеквадратичный остаток по округлённым числам воспроизводится
как 0,02752. Мы применили тот же принцип к другим факторам и разности
долей точных четвёрок. Ссылка на репозиторий находится на с. 7.
В проверенной [calculate_pseudo_icc_factor_level](https://github.com/fangzy96/FVA/blob/4913a3e41e56440b8d4982c0e8fcdf6dac616f43/plot_fva_level.py#L300-L366)
реализована однофакторная оценка. [process_model_icc](https://github.com/fangzy96/FVA/blob/4913a3e41e56440b8d4982c0e8fcdf6dac616f43/plot_fva_level.py#L369-L413)
объединяет такие серии. Для одновременной проверки двух факторов написан
[отдельный расчёт](../../tools/cross_routing.py) с точными дробями.
При нулевом разбросе доли не определены. Файл LICENSE в корне этой
ревизии не найден.

## Оптимизатор и размер шага

[Bolatov и соавт., табл. 1 и §4.3](../../../sdlc/.arxiv/pdf/2609.23055v1.pdf#page=5)
настраивали оптимизаторы отдельно. На LM1B/DUO у Muon и AdamW
соответственно 61,6 и 68,2 по perplexity, на QM9/UDLM — 2,069 и 2,072.
Задачи, бюджеты и метрики отличаются от выбора по ключу с EOS.
[Таблица 5](../../../sdlc/.arxiv/pdf/2609.23055v1.pdf#page=23) показывает
различия и в других параметрах AdamW. В частности, на LM1B использованы
0,0003, коэффициенты 0,8 и 0,999, затухание весов 0,3 и ограничение нормы 1.

- [AdamW](https://github.com/armanbolatov/diffusion-baselines/blob/de0b9f747e59399696e08a62ecaee1e075493314/src/optim/adamw.py#L5-L8)
  опирается на реализацию PyTorch.
- [Trainer](https://github.com/armanbolatov/diffusion-baselines/blob/de0b9f747e59399696e08a62ecaee1e075493314/src/trainer.py#L49-L100)
  обновляет шаг и допускает отсечение градиентов.
- [Расписания](https://github.com/armanbolatov/diffusion-baselines/blob/de0b9f747e59399696e08a62ecaee1e075493314/src/optim/schedule.py#L19-L45)
  включают разогрев и вариант с последующим снижением. В корне данной
  ревизии не нашли LICENSE.

Ещё один источник — [исследование ассоциативной памяти](../../../sdlc/.arxiv/pdf/2604.26841v2.pdf#page=1).
В [конфигурации](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/configs/config.yaml#L59-L75)
есть шаг 0,0003, коэффициенты 0,9 и 0,999, нулевое затухание весов и
ограничение нормы 1. Сверены [создание AdamW](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/trainer_base.py#L394-L404)
и [разогрев на 2 500 шагов](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/configs/lr_scheduler/constant_warmup.yaml#L1-L2).
В [начале конфигурации](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/configs/config.yaml#L1-L20)
по умолчанию другой корпус, чем в опыте LM1B на с. 13 PDF. Фактические
параметры отдельного запуска из конфигурации по умолчанию не следуют.
На этой ревизии [лицензия MIT](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/LICENSE).

**Решение для [ADR-0024](../adr/0024-binding-step.md).** Взять из источников
порядок величины шага. Внутри пары менять только постоянный шаг AdamW
при одинаковом бюджете. Не включать разогрев, EMA или отсечение. Для
честного сравнения AdamW и Muon позднее понадобятся явное распределение
параметров между алгоритмами и равный бюджет подбора. У
[PlaidQ, с. 10 и 24](../../../sdlc/.arxiv/pdf/2609.04531v1.pdf#page=10)
сочетаются две схемы обновления в непрерывной модели. Для этой записи
в индексе есть v2, на диске проверена v1. Адрес проекта со с. 1 при
проверке вернул 404. Реализацию не подтверждаем.

## Что измерить при потере правильного ответа

В [ADR-0022](../adr/0022-binding-routing.md) при seed 17 первая буква
верна во всех 1 080 случаях held, после генерации потеряно 11 букв.
Две ссылки на с. 1 соответствующих PDF из нашей очереди полезны для
отдельной диагностики. В текущие критерии эти измерения не добавляли.

1. [DLIG, с. 5](../../../sdlc/.arxiv/pdf/2610.01177v2.pdf#page=5).
   [Сбор вероятностей](https://github.com/darpanaswal/DLIG/blob/fbe463fcb6245f6bc4bb6b545e8f144c4a4d3f0b/experiments/wic/wic_commitment.py#L135-L180)
   различает полную вероятность и отношение для двух ответов.
   [commit_step](https://github.com/darpanaswal/DLIG/blob/fbe463fcb6245f6bc4bb6b545e8f144c4a4d3f0b/helpers/analyze_wic.py#L189-L208)
   выбирает вариант по последнему отношению и ищет первый момент, с
   которого его полная вероятность сохраняется не ниже 0,5. В PDF
   неравенство строгое. В коде отсутствие момента и последний шаг
   могут совпасть. Для Uniform различать эти случаи и отдельно вести
   траектории эталонной и выданной букв. Модель авторов маскированная.
   Файл LICENSE в корне исследованной ревизии не найден.
2. [Ассоциативная память, с. 7–8](../../../sdlc/.arxiv/pdf/2604.26841v2.pdf#page=7).
   [get_cond_entropy](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/eval_entropy.py#L37-L57)
   повторно искажает ввод и работает с вероятностями по словарю.
   [_compare_sequences](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/eval_fixed_point.py#L254-L321)
   различает факт изменения и восстановление токена. Для нашей задачи
   важно отличать прогноз чистой буквы от случайного сэмпла и проверять
   EOS. Условная вероятность выбора поля из двух позиций не определяет
   энтропию распределения по словарю.

[DreamingGoose, с. 4 и 7](../../../sdlc/.arxiv/pdf/2609.34253v1.pdf#page=7)
показывает ещё один возможный источник различий между запусками —
расписание сложности поиска. Число успешных запусков само по себе не
объясняет, какое свойство обучения привело к успеху.
