# Репозитории для диффузионного GPT-R

Срез на 25 декабря 2026 года. В каталоге 59 публичных проектов. Раздел 1 охватывает основные реализации, в том числе обсуждённые ранее. Дальше идут альтернативы, инструменты и фоновые работы. Доступ к коду, выпуск весов, реализация обучения и наличие лицензии — разные свойства. Для каждого проекта прочитаны доступные сведения README, для первых 11 сверены пути в дереве GitHub. Чужие скрипты обучения здесь не запускались.

**Начать с четырёх проектов.** Для минимального loss взять за ориентир MDLM, для адаптации без сдвига — dLLM, со сдвигом — DiffuLLaMA. Для практической генерации проверить LLaDA. Для полноценных скриптов предобучения и SFT полезен SMDM. BD3-LM и Fast-dLLM понадобятся после правильного базового семплера.

SPDX — подсказка по данным API GitHub на дату сбора. «?» означает, что API не дал однозначного идентификатора или информация не запрашивалась для этой строки. Проверить LICENSE на выбранном коммите и отдельные условия весов и данных до переноса. При неясных правах реализовать формулу самостоятельно по статье.

[Mercury](../../../../sdlc/.arxiv/pdf/2506.17298v1.pdf) оставлен в библиографии. Подтверждённого авторского репозитория тренера Mercury в этом срезе нет. Проекты, которые вызывают API Mercury, не считаются реализациями модели.

## 1. Отправная точка для GPT-R

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [HKUNLP/DiffuLLaMA](https://github.com/HKUNLP/DiffuLLaMA) · [README](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/README.md) | Перенос GPT и LLaMA, сдвиг головы, управление причинностью и обучение. Первый образец для варианта B. | S05, S09 | ? |
| [ZHZisZZ/dllm](https://github.com/ZHZisZZ/dllm) · [README](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/README.md) | Общая библиотека, Tiny-A2D, обучение и декодирование. Второй образец для варианта A. | S05, S06, S09 | Apache-2.0 |
| [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm) · [README](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/README.md) | Эталон masked diffusion, параметризация, loss, семплеры и оценка. | S04, S07 | Apache-2.0 |
| [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA) · [README](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/README.md) | Генерация, оценка и руководство по обучению. Проверять отделение промпта, выбор позиций и EOS. | S04, S06, S07 | ? |
| [ML-GSAI/SMDM](https://github.com/ML-GSAI/SMDM) · [README](https://github.com/ML-GSAI/SMDM/blob/583aa4716d17728dbb825aec6c24a121164d616a/README.md) | Предобучение, дообучение и оценка моделей на масках. Сравнить нормировку и выбор шума. | S04, S06, S09 | Apache-2.0 |
| [DreamLM/Dream](https://github.com/DreamLM/Dream) · [README](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/README.md) | Адаптация AR, генерация, SFT и оценка. Сопоставить позиции логитов. | S05, S07, S09 | Apache-2.0 |
| [kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms) · [README](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/README.md) | Блочная диффузия, генерация длинных ответов и структура attention. | S10 | Apache-2.0 |
| [louaaron/Score-Entropy-Discrete-Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) · [README](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/README.md) | Обучение отношений вероятностей и дискретные переходы как альтернативная модель. | S00, S04 | MIT |
| [google-deepmind/md4](https://github.com/google-deepmind/md4) · [README](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/README.md) | Независимая реализация masked diffusion и обобщённых расписаний. | S00, S04 | Apache-2.0 |
| [ML-GSAI/RADD](https://github.com/ML-GSAI/RADD) · [README](https://github.com/ML-GSAI/RADD/blob/33fce537c0061118d72fa1d0f3de1cef90bf1d56/README.md) | Условные распределения чистых токенов. Сравнить предсказание без embedding времени. | S04, S05 | Apache-2.0 |
| [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM) · [README](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/README.md) | Кэш и параллельные решения в v1, блочный вариант v2. Требуется сверка качества с полным пересчётом. | S10 | Apache-2.0 |

## 2. Конверсия, гибриды и малые модели

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [pengzhangzhi/Open-dLLM](https://github.com/pengzhangzhi/Open-dLLM) · [README](https://github.com/pengzhangzhi/Open-dLLM/blob/main/README.md) | Сопоставление представлений AR и диффузионной модели с учителем. | S09 | Apache-2.0 |
| [RuurdKuiper/BYOD](https://github.com/RuurdKuiper/BYOD) · [README](https://github.com/RuurdKuiper/BYOD/blob/main/README.md) | Малогабаритный опыт конверсии. Проверить обучаемость новой строки словаря при LoRA. | S09 | MIT |
| [JetAstra/SDAR](https://github.com/JetAstra/SDAR) · [README](https://github.com/JetAstra/SDAR/blob/main/README.md) | Гибридная генерация и переход от декодера к блокам. | S10 | MIT |
| [inclusionAI/LLaDA2.0](https://github.com/inclusionAI/LLaDA2.0) · [README](https://github.com/inclusionAI/LLaDA2.0/blob/main/README.md) | Обзор семейства LLaDA2.X, ссылки на веса и компоненты обучения и инференса. | S09, S10 | Apache-2.0 |
| [inclusionAI/dFactory](https://github.com/inclusionAI/dFactory) · [README](https://github.com/inclusionAI/dFactory/blob/main/README.md) | Отдельный инструментарий обучения из экосистемы LLaDA2.X. Проверить пригодность для собственного класса. | S09 | Apache-2.0 |
| [mit-han-lab/d-OPD](https://github.com/mit-han-lab/d-OPD) · [README](https://github.com/mit-han-lab/d-OPD/blob/main/README.md) | Дистилляция блочной модели с AR-учителем и разными доступными контекстами. | S10 | MIT |
| [caiovicentino/arche](https://github.com/caiovicentino/arche) · [README](https://github.com/caiovicentino/arche/blob/main/README.md) | Контролируемое сравнение расходов и качества двух семейств. | S08, S09 | MIT |
| [pcbrom/homebrewed-slms](https://github.com/pcbrom/homebrewed-slms) · [README](https://github.com/pcbrom/homebrewed-slms/blob/main/README.md) | Сравнение небольших моделей, переносимость бюджетов и метрик на GPT-R. | S09 | ? |
| [JarvisPei/MemDLM](https://github.com/JarvisPei/MemDLM) · [README](https://github.com/JarvisPei/MemDLM/blob/main/README.md) | Обучение с памятью. Развести архитектурную память и пользовательское поле контекста. | S09 | MIT |

## 3. Другие параметризации и обучение

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [HKUNLP/reparam-discrete-diffusion](https://github.com/HKUNLP/reparam-discrete-diffusion) · [README](https://github.com/HKUNLP/reparam-discrete-diffusion/blob/main/README.md) | Репараметризация категориальных переходов для генерации текста. | S04 | Apache-2.0 |
| [ehoogeboom/multinomial_diffusion](https://github.com/ehoogeboom/multinomial_diffusion) · [README](https://github.com/ehoogeboom/multinomial_diffusion/blob/main/README.md) | Мультиномиальный шум как альтернатива поглощающему состоянию. | S00 | ? |
| [kuleshov-group/duel](https://github.com/kuleshov-group/duel) · [README](https://github.com/kuleshov-group/duel/blob/main/README.md) | Точное правдоподобие для специальной постановки, полезно при выборе метрик. | S08 | Apache-2.0 |
| [s-sahoo/duo](https://github.com/s-sahoo/duo) · [README](https://github.com/s-sahoo/duo/blob/main/README.md) | Двойственность дискретной и непрерывной диффузии, семейство семплеров. | S04, S07 | Apache-2.0 |
| [s-sahoo/Eso-LMs](https://github.com/s-sahoo/Eso-LMs) · [README](https://github.com/s-sahoo/Eso-LMs/blob/main/README.md) | Любой порядок заполнения позиций. Контроль зависимости от порядка. | S07 | Apache-2.0 |
| [MinkaiXu/Energy-Diffusion-LLM](https://github.com/MinkaiXu/Energy-Diffusion-LLM) · [README](https://github.com/MinkaiXu/Energy-Diffusion-LLM/blob/main/README.md) | Энергетический подход к текстовой генерации. | S00 | MIT |
| [JaeyeonKim01/PUMA](https://github.com/JaeyeonKim01/PUMA) · [README](https://github.com/JaeyeonKim01/PUMA/blob/main/README.md) | Прогрессивное раскрытие при обучении и влияние на дисперсию. | S09 | ? |
| [jdeschena/sdtt](https://github.com/jdeschena/sdtt) · [README](https://github.com/jdeschena/sdtt/blob/main/README.md) | Самодистилляция для уменьшения числа проходов. | S10 | ? |

## 4. Длина, кэш и порядок заполнения

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [horseee/dKV-Cache](https://github.com/horseee/dKV-Cache) · [README](https://github.com/horseee/dKV-Cache/blob/main/README.md) | Стратегии повторного использования KV при изменяемом контексте. | S10 | ? |
| [maomaocun/dLLM-cache](https://github.com/maomaocun/dLLM-cache) · [README](https://github.com/maomaocun/dLLM-cache/blob/main/README.md) | Адаптивное кэширование при декодировании. | S10 | Apache-2.0 |
| [inclusionAI/dInfer](https://github.com/inclusionAI/dInfer) · [README](https://github.com/inclusionAI/dInfer/blob/master/README.md) | Инференс диффузионных языковых моделей, пакетирование и измерение скорости. | S10 | Apache-2.0 |
| [Ringo-Star/FastdLLM_plusplus](https://github.com/Ringo-Star/FastdLLM_plusplus) · [README](https://github.com/Ringo-Star/FastdLLM_plusplus/blob/main/README.md) | Правило выбора раскрываемых токенов с учётом совместимости. | S10 | Apache-2.0 |
| [OpenMOSS/LongLLaDA](https://github.com/OpenMOSS/LongLLaDA) · [README](https://github.com/OpenMOSS/LongLLaDA/blob/main/README.md) | Длинный контекст. Проверять длину памяти и смещение позиции. | S08 | ? |
| [Li-Jinsong/DAEDAL](https://github.com/Li-Jinsong/DAEDAL) · [README](https://github.com/Li-Jinsong/DAEDAL/blob/main/README.md) | Изменяемая длина ответа без нового обучения. | S07, S10 | Apache-2.0 |
| [Crys-Chen/DPad](https://github.com/Crys-Chen/DPad) · [README](https://github.com/Crys-Chen/DPad/blob/main/README.md) | Отбрасывание суффикса и его влияние на вычисления. | S10 | Apache-2.0 |
| [yjyddq/rho-EOS](https://github.com/yjyddq/rho-EOS) · [README](https://github.com/yjyddq/rho-EOS/blob/main/README.md) | Управление длиной и вероятностью завершения. | S07 | Apache-2.0 |
| [liusulin/DDPD](https://github.com/liusulin/DDPD) · [README](https://github.com/liusulin/DDPD/blob/main/README.md) | Планирование порядка устранения шума. | S07 | MIT |
| [Perseus037/FoldBlock](https://github.com/Perseus037/FoldBlock) · [README](https://github.com/Perseus037/FoldBlock/blob/main/README.md) | Проверка зависимостей по разные стороны границы блока. | S10 | Apache-2.0 |

## 5. Задачи, предпочтения и мультимодальность

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [HKUNLP/diffusion-vs-ar](https://github.com/HKUNLP/diffusion-vs-ar) · [README](https://github.com/HKUNLP/diffusion-vs-ar/blob/main/README.md) | Сравнение reasoning и планирования с AR. | S08 | Apache-2.0 |
| [autonomousvision/mdpo](https://github.com/autonomousvision/mdpo) · [README](https://github.com/autonomousvision/mdpo/blob/main/README.md) | Согласование обучения и генерации, отдельный последующий эксперимент. | S10 | ? |
| [dllm-reasoning/d1](https://github.com/dllm-reasoning/d1) · [README](https://github.com/dllm-reasoning/d1/blob/main/README.md) | Дообучение reasoning и RL. Потребуется отдельная оценка награды. | S10 | Apache-2.0 |
| [ML-GSAI/LLaDA-V](https://github.com/ML-GSAI/LLaDA-V) · [README](https://github.com/ML-GSAI/LLaDA-V/blob/main/README.md) | Визуальные инструкции, условная генерация. Вне текстового MVP. | S00 | ? |

## 6. Другие подходы к генерации текста

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [XiangLi1999/Diffusion-LM](https://github.com/XiangLi1999/Diffusion-LM) · [README](https://github.com/XiangLi1999/Diffusion-LM/blob/main/README.md) | Управляемая генерация в непрерывном пространстве. | S00 | Apache-2.0 |
| [Shark-NLP/DiffuSeq](https://github.com/Shark-NLP/DiffuSeq) · [README](https://github.com/Shark-NLP/DiffuSeq/blob/main/README.md) | Условное преобразование последовательностей, версии 1 и 2. | S00 | MIT |
| [Hzfinfdu/Diffusion-BERT](https://github.com/Hzfinfdu/Diffusion-BERT) · [README](https://github.com/Hzfinfdu/Diffusion-BERT/blob/main/README.md) | Переиспользование предобученного двунаправленного Transformer. | S00 | Apache-2.0 |
| [allenai/tess-diffusion](https://github.com/allenai/tess-diffusion) · [README](https://github.com/allenai/tess-diffusion/blob/main/README.md) | Симплекс и self-conditioning. | S00 | Apache-2.0 |
| [hamishivi/tess-2](https://github.com/hamishivi/tess-2) · [README](https://github.com/hamishivi/tess-2/blob/main/README.md) | Масштабирование симплексной диффузии для текста. | S00 | MIT |
| [igul222/plaid](https://github.com/igul222/plaid) · [README](https://github.com/igul222/plaid/blob/main/README.md) | Непрерывная модель для оценки правдоподобия. | S08 | ? |
| [yegcjs/diffusionllm](https://github.com/yegcjs/diffusionllm) · [README](https://github.com/yegcjs/diffusionllm/blob/main/README.md) | Инструкционное обучение и задачи контролируемой генерации. | S06 | ? |
| [shentianxiao/FiLM](https://github.com/shentianxiao/FiLM) · [README](https://github.com/shentianxiao/FiLM/blob/main/README.md) | Заполнение пропусков в произвольном порядке, контроль с иной целью обучения. | S08 | ? |

## 7. Базовые и смежные реализации

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [facebookresearch/DiT](https://github.com/facebookresearch/DiT) · [README](https://github.com/facebookresearch/DiT/blob/main/README.md) | Исходная DiT для изображений, блоки Transformer и условие времени. | S00 | ? |
| [google-research/maskgit](https://github.com/google-research/maskgit) · [README](https://github.com/google-research/maskgit/blob/main/README.md) | Итеративное заполнение дискретных визуальных токенов по уверенности. | S07 | ? |
| [hojonathanho/diffusion](https://github.com/hojonathanho/diffusion) · [README](https://github.com/hojonathanho/diffusion/blob/master/README.md) | Базовая реализация DDPM для проверки обозначений и расписаний. | S00 | ? |
| [yang-song/score_sde_pytorch](https://github.com/yang-song/score_sde_pytorch) · [README](https://github.com/yang-song/score_sde_pytorch/blob/main/README.md) | Непрерывные score-модели и численные методы. | S00 | ? |
| [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion) · [README](https://github.com/CompVis/latent-diffusion/blob/main/README.md) | Диффузия в латентном пространстве изображений, фон для сравнения архитектур. | S00 | ? |
| [google-research/bert](https://github.com/google-research/bert) · [README](https://github.com/google-research/bert/blob/master/README.md) | Контроль с обычным masked language modeling. | S00 | ? |

## 8. Обзоры, учебные материалы и инфраструктура

| Проект и источник | Практическая роль | Этап | SPDX |
|---|---|---|---|
| [VILA-Lab/Awesome-DLMs](https://github.com/VILA-Lab/Awesome-DLMs) · [README](https://github.com/VILA-Lab/Awesome-DLMs/blob/main/README.md) | Указатель к обзору. Использован для расширения поиска по ID. | S00 | ? |
| [lamm-mit/DiffusionLLM](https://github.com/lamm-mit/DiffusionLLM) · [README](https://github.com/lamm-mit/DiffusionLLM/blob/main/README.md) | Учебный проект. Проверить простой цикл обучения на малом корпусе. | S00 | ? |
| [huggingface/diffusers](https://github.com/huggingface/diffusers) · [README](https://github.com/huggingface/diffusers/blob/main/README.md) | Инфраструктура diffusion pipelines, отдельные реализации DiT. Не готовый тренер GPT-R. | S00 | ? |

## Точки входа в код

Пути ниже сверены с полным деревом на указанном SHA. В ссылках закреплены все 40 символов коммита. Открывая другие материалы, сверять их версию отдельно.

| Проект | Коммит | Файлы |
|---|---|---|
| HKUNLP/DiffuLLaMA | [c17e897f64](https://github.com/HKUNLP/DiffuLLaMA/tree/c17e897f6476c174b4623da594e4c65554f1613d) | [DiffuLLaMA-training/train.py](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/DiffuLLaMA-training/train.py) · [LLaMA-Factory/src/llamafactory/attention_patch.py](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/LLaMA-Factory/src/llamafactory/attention_patch.py) · [LLaMA-Factory/src/llamafactory/train/ddm/trainer.py](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/LLaMA-Factory/src/llamafactory/train/ddm/trainer.py) · [inf_diffullama.py](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/inf_diffullama.py) |
| ZHZisZZ/dllm | [ca176752fb](https://github.com/ZHZisZZ/dllm/tree/ca176752fbceec49c6b4777a2c18ae88e4eb10ed) | [examples/a2d/mdlm/sft.py](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/examples/a2d/mdlm/sft.py) · [dllm/core/trainers/mdlm.py](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/dllm/core/trainers/mdlm.py) · [dllm/core/samplers/mdlm.py](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/dllm/core/samplers/mdlm.py) · [examples/a2d/bd3lm/sft.py](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/examples/a2d/bd3lm/sft.py) |
| kuleshov-group/mdlm | [22cd7e54c2](https://github.com/kuleshov-group/mdlm/tree/22cd7e54c2f27c21971297ca6186c26896de8bb8) | [diffusion.py](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/diffusion.py) · [noise_schedule.py](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/noise_schedule.py) · [main.py](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/main.py) |
| ML-GSAI/LLaDA | [9182493720](https://github.com/ML-GSAI/LLaDA/tree/9182493720ed723ef8031210d85959364e51cbe0) | [GUIDELINES.md](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/GUIDELINES.md) · [generate.py](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py) · [get_log_likelihood.py](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/get_log_likelihood.py) · [eval_illada.py](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/eval_illada.py) |
| ML-GSAI/SMDM | [583aa4716d](https://github.com/ML-GSAI/SMDM/tree/583aa4716d17728dbb825aec6c24a121164d616a) | [pretrain/train_mdm.py](https://github.com/ML-GSAI/SMDM/blob/583aa4716d17728dbb825aec6c24a121164d616a/pretrain/train_mdm.py) · [sft/finetune_mdm.py](https://github.com/ML-GSAI/SMDM/blob/583aa4716d17728dbb825aec6c24a121164d616a/sft/finetune_mdm.py) · [evaluate_diff.py](https://github.com/ML-GSAI/SMDM/blob/583aa4716d17728dbb825aec6c24a121164d616a/evaluate_diff.py) |
| DreamLM/Dream | [31f94a60d1](https://github.com/DreamLM/Dream/tree/31f94a60d187e3fd481fee3bbc2c732eb94a879c) | [src/trainer/fsdp_sft_trainer.py](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/src/trainer/fsdp_sft_trainer.py) · [demo_completion.py](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/demo_completion.py) · [demo_multiturn_chat.py](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/demo_multiturn_chat.py) |
| kuleshov-group/bd3lms | [1c3e8f43d8](https://github.com/kuleshov-group/bd3lms/tree/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7) | [diffusion.py](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/diffusion.py) · [noise_schedule.py](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/noise_schedule.py) · [dataloader.py](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/dataloader.py) |
| louaaron/Score-Entropy-Discrete-Diffusion | [0605786da5](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/tree/0605786da5ccb5747545e26d66fdf477187598b6) | [graph_lib.py](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/graph_lib.py) · [losses.py](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/losses.py) · [sampling.py](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/sampling.py) |
| google-deepmind/md4 | [b9fbf29216](https://github.com/google-deepmind/md4/tree/b9fbf29216f818cccff46cb5727199f86f35593e) | [md4/models/diffusion/md4.py](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/md4/models/diffusion/md4.py) · [md4/networks/transformer.py](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/md4/networks/transformer.py) · [md4/train.py](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/md4/train.py) |
| ML-GSAI/RADD | [33fce537c0](https://github.com/ML-GSAI/RADD/tree/33fce537c0061118d72fa1d0f3de1cef90bf1d56) | [losses.py](https://github.com/ML-GSAI/RADD/blob/33fce537c0061118d72fa1d0f3de1cef90bf1d56/losses.py) · [sampling.py](https://github.com/ML-GSAI/RADD/blob/33fce537c0061118d72fa1d0f3de1cef90bf1d56/sampling.py) · [catsample.py](https://github.com/ML-GSAI/RADD/blob/33fce537c0061118d72fa1d0f3de1cef90bf1d56/catsample.py) |
| NVlabs/Fast-dLLM | [a9b81e4caa](https://github.com/NVlabs/Fast-dLLM/tree/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b) | [v1/llada/generate.py](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/v1/llada/generate.py) · [v1/dream/model/generation_utils.py](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/v1/dream/model/generation_utils.py) · [v2/README.md](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/v2/README.md) |
