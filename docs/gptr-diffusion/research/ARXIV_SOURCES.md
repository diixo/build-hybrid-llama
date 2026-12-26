# Публикации для разработки GPT-R

Подборка из 92 работ с фиксированными версиями. Первые 12 — обязательный маршрут чтения для пилота. Остальные нужны для выбора альтернатив, проверки границ метода и проектирования сравнений. Заметка справа формулирует инженерное применение, а не пересказ выводов авторов. Обозначения M1–M6 раскрыты в MATH.md, S00–S10 — в сценарии.

Расширенный реестр на 5 064 записи хранится в research/arxiv_index.csv и research/arxiv_index.jsonl. Условия поиска и ограничения описаны в SEARCH.md. Пары с репозиториями вынесены в PAPER_TO_CODE.md. Дата среза — 25 декабря 2026 года.

## 1. Обязательное ядро для первого эксперимента

| arXiv | Публикация | Что проверить на GPT-R | Связь |
|---|---|---|---|
| [2107.03006v3](../../../../sdlc/.arxiv/pdf/2107.03006v3.pdf) | Structured Denoising Diffusion Models in Discrete State-Spaces | D3PM. Вывести матрицу категориального перехода и поглощающее состояние. Проверить суммы строк. | M1 |
| [2406.04329v4](../../../../sdlc/.arxiv/pdf/2406.04329v4.pdf) | Simplified and Generalized Masked Diffusion for Discrete Data | MD4. Связать вес восстановления с производной расписания. Установить пределы при нулевом шуме. | M2 |
| [2406.07524v2](../../../../sdlc/.arxiv/pdf/2406.07524v2.pdf) | Simple and Effective Masked Diffusion Language Models | MDLM. Зафиксировать параметризацию без выдачи MASK, копирование известного токена и взвешенную CE. | M2 |
| [2406.03736v4](../../../../sdlc/.arxiv/pdf/2406.03736v4.pdf) | Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data | RADD. Рассмотреть условное распределение чистого токена без явного входа времени при поглощении. | M2 |
| [2410.18514v3](../../../../sdlc/.arxiv/pdf/2410.18514v3.pdf) | Scaling up Masked Diffusion Models on Text | SMDM. Что значит масштабировать masked diffusion при фиксированном вычислительном бюджете. | S09 |
| [2502.09992v3](../../../../sdlc/.arxiv/pdf/2502.09992v3.pdf) | Large Language Diffusion Models | LLaDA. Оставить условие видимым, маскировать ответ, определить знаменатель, роль длины и EOS. | M3 |
| [2410.17891v3](../../../../sdlc/.arxiv/pdf/2410.17891v3.pdf) | Scaling Diffusion Language Models via Adaptation from Autoregressive Models | DiffuLLaMA. Сопоставить перенос AR-головы со сдвигом и режим внимания по этапам. | M4 |
| [2508.15487v1](../../../../sdlc/.arxiv/pdf/2508.15487v1.pdf) | Dream 7B: Diffusion Large Language Models | Dream. Второй пример переноса AR, сверить индексы логитов, SFT и сэмплирование. | S05 |
| [2602.22661v1](../../../../sdlc/.arxiv/pdf/2602.22661v1.pdf) | dLLM: Simple Diffusion Language Modeling | dLLM. Сверить общий формализм и практический Tiny-A2D без сдвига. Повторить малый опыт на GPT-R. | M4 |
| [2503.09573v3](../../../../sdlc/.arxiv/pdf/2503.09573v3.pdf) | Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models | BD3-LM. Отделить авторегрессию между блоками от двунаправленности внутри блока. | M6 |
| [2409.02908v6](../../../../sdlc/.arxiv/pdf/2409.02908v6.pdf) | Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling | Сверить выборку категориальных исходов в FP32 и эталоне FP64, найти смещение в хвостах. | M5 |
| [2511.18159v2](../../../../sdlc/.arxiv/pdf/2511.18159v2.pdf) | Bringing Stability to Diffusion: Decomposing and Reducing Variance of Training Masked Diffusion Models | Разложение дисперсии градиента. Сравнить независимое и стратифицированное время. | S09 |

## 2. Математические основания и границы применимости

| arXiv | Публикация | Что проверить на GPT-R | Связь |
|---|---|---|---|
| [1503.03585v8](../../../../sdlc/.arxiv/pdf/1503.03585v8.pdf) | Deep Unsupervised Learning using Nonequilibrium Thermodynamics | Прямой процесс разрушения данных и обучаемый обратный переход. Ввести обозначения времени. | M1 |
| [1907.05600v3](../../../../sdlc/.arxiv/pdf/1907.05600v3.pdf) | Generative Modeling by Estimating Gradients of the Data Distribution | Непрерывное поле score как исходная идея. Для категорий нужна дискретная замена. | S00 |
| [2006.11239v2](../../../../sdlc/.arxiv/pdf/2006.11239v2.pdf) | Denoising Diffusion Probabilistic Models | DDPM. Проследить факторизацию и вариационную границу. Гауссовский MSE относится к другому пространству. | M1 |
| [2010.02502v4](../../../../sdlc/.arxiv/pdf/2010.02502v4.pdf) | Denoising Diffusion Implicit Models | DDIM. Проверить, какие допущения нужны для сокращения числа шагов в непрерывной модели. | S10 |
| [2011.13456v2](../../../../sdlc/.arxiv/pdf/2011.13456v2.pdf) | Score-Based Generative Modeling through Stochastic Differential Equations | Score-SDE. Сопоставить обращение времени для диффузии и скачкообразного процесса. | S00 |
| [2102.05379v3](../../../../sdlc/.arxiv/pdf/2102.05379v3.pdf) | Argmax Flows and Multinomial Diffusion: Learning Categorical Distributions | Сравнить замену на случайный токен с поглощающей маской. Меняются обратные переходы. | M1 |
| [2205.14987v2](../../../../sdlc/.arxiv/pdf/2205.14987v2.pdf) | A Continuous Time Framework for Discrete Denoising Models | CTMC. Проверить семантику интенсивности перехода между дискретными состояниями. | M5 |
| [2302.05737v3](../../../../sdlc/.arxiv/pdf/2302.05737v3.pdf) | A Reparameterized Discrete Diffusion Model for Text Generation | Сопоставить репараметризацию дискретного обратного шага с явным решением раскрыть токен. | M5 |
| [2310.16834v3](../../../../sdlc/.arxiv/pdf/2310.16834v3.pdf) | Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution | SEDD. Объяснить, как оценка отношения вероятностей отличается от параметризации через x₀. | M2 |
| [2406.01572v4](../../../../sdlc/.arxiv/pdf/2406.01572v4.pdf) | Unlocking Guidance for Discrete State-Space Diffusion and Flow Models | Управление условным распределением на дискретных состояниях. Учесть цену дополнительного forward. | S10 |
| [2407.15595v2](../../../../sdlc/.arxiv/pdf/2407.15595v2.pdf) | Discrete Flow Matching | Discrete flow matching. Сравнить семейства путей и скоростей при фиксированных концах. | S00 |
| [2410.21357v4](../../../../sdlc/.arxiv/pdf/2410.21357v4.pdf) | Energy-Based Diffusion Language Models for Text Generation | Энергетическая модель для текста. Проверить способ нормализации перед сравнением. | S00 |
| [2506.10892v3](../../../../sdlc/.arxiv/pdf/2506.10892v3.pdf) | The Diffusion Duality | Связи дискретного и непрерывного подхода. Какие утверждения зависят от типа шума. | S00 |
| [2602.21185v2](../../../../sdlc/.arxiv/pdf/2602.21185v2.pdf) | The Diffusion Duality, Chapter II: Ψ-Samplers | Дополнительный класс семплеров. Потребовать вывод для используемого процесса до внедрения. | S10 |
| [2603.01367v3](../../../../sdlc/.arxiv/pdf/2603.01367v3.pdf) | DUEL: Exact Likelihood Reshapes Masked Diffusion Scaling Laws and Beyond | Точная оценка правдоподобия в специальной конструкции. Проверить требования перед отчётом о PPL. | S08 |

## 3. Основа GPT-R, предшественники и альтернативные пространства

| arXiv | Публикация | Что проверить на GPT-R | Связь |
|---|---|---|---|
| [1706.03762v7](../../../../sdlc/.arxiv/pdf/1706.03762v7.pdf) | Attention Is All You Need | Самовнимание, масштабирование, роль разрешённых ключей и фильтра будущего. | S03 |
| [1810.04805v2](../../../../sdlc/.arxiv/pdf/1810.04805v2.pdf) | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | BERT. Контроль с фиксированным MLM. Сопоставить распределение уровней шума и процедуру генерации. | S09 |
| [1901.02860v3](../../../../sdlc/.arxiv/pdf/1901.02860v3.pdf) | Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context | Transformer-XL. Отличать внутреннюю сегментную память от явного поля memory в запросе. | S08 |
| [1904.09324v2](../../../../sdlc/.arxiv/pdf/1904.09324v2.pdf) | Mask-Predict: Parallel Decoding of Conditional Masked Language Models | Mask-Predict. Контроль с итеративным исправлением по уверенности. | S07 |
| [1910.13461v1](../../../../sdlc/.arxiv/pdf/1910.13461v1.pdf) | BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension | BART. Контроль с порчей и восстановлением последовательности, отдельным декодером. | S00 |
| [2002.05202v1](../../../../sdlc/.arxiv/pdf/2002.05202v1.pdf) | GLU Variants Improve Transformer | Сверить гейтированный MLP и фактическую ширину слоя в исходном коде. | S02 |
| [2104.09864v5](../../../../sdlc/.arxiv/pdf/2104.09864v5.pdf) | RoFormer: Enhanced Transformer with Rotary Position Embedding | RoPE. Оставить индексы позиций согласованными при дополнении и разделении сегментов. | S03 |
| [2106.09685v2](../../../../sdlc/.arxiv/pdf/2106.09685v2.pdf) | LoRA: Low-Rank Adaptation of Large Language Models | LoRA. Посчитать обучаемые параметры и проверить градиент нового embedding. | S09 |
| [2112.10752v2](../../../../sdlc/.arxiv/pdf/2112.10752v2.pdf) | High-Resolution Image Synthesis with Latent Diffusion Models | Латентная диффузия изображений. Очертить отличие непрерывного латента от текстовых ID. | S00 |
| [2202.04200v1](../../../../sdlc/.arxiv/pdf/2202.04200v1.pdf) | MaskGIT: Masked Generative Image Transformer | MaskGIT. Источник эвристики выбора наиболее уверенных позиций. | M5 |
| [2205.14217v1](../../../../sdlc/.arxiv/pdf/2205.14217v1.pdf) | Diffusion-LM Improves Controllable Text Generation | Diffusion-LM. Цена возврата от эмбеддингов к токенам и управляемость генерации. | S00 |
| [2210.08933v3](../../../../sdlc/.arxiv/pdf/2210.08933v3.pdf) | DiffuSeq: Sequence to Sequence Text Generation with Diffusion Models | DiffuSeq. Трактовка условного seq2seq и незашумляемой части контекста. | S06 |
| [2210.17432v2](../../../../sdlc/.arxiv/pdf/2210.17432v2.pdf) | SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for Text Generation and Modular Control | SSD-LM. Сравнить симплексный шум и полуавторегрессию. | S10 |
| [2211.15029v2](../../../../sdlc/.arxiv/pdf/2211.15029v2.pdf) | DiffusionBERT: Improving Generative Masked Language Models with Diffusion Models | DiffusionBERT. Разница между исходным двунаправленным и причинным чекпойнтом. | S05 |
| [2212.09748v2](../../../../sdlc/.arxiv/pdf/2212.09748v2.pdf) | Scalable Diffusion Models with Transformers | DiT. Архитектурный прецедент Transformer в роли денойзера для изображений. Оценить цену условия времени. | S00 |
| [2302.13971v1](../../../../sdlc/.arxiv/pdf/2302.13971v1.pdf) | LLaMA: Open and Efficient Foundation Language Models | LLaMA. Контекст для RMSNorm, RoPE и MLP. Согласовать формы с реальным GPT-R. | S02 |
| [2305.08379v2](../../../../sdlc/.arxiv/pdf/2305.08379v2.pdf) | TESS: Text-to-Text Self-Conditioned Simplex Diffusion | TESS. Вариант self-conditioning в пространстве симплекса. | S10 |
| [2305.18619v1](../../../../sdlc/.arxiv/pdf/2305.18619v1.pdf) | Likelihood-Based Diffusion Language Models | PLAiD. Сравнить способы оценки вероятности при непрерывных латентах. | S08 |
| [2308.12219v3](../../../../sdlc/.arxiv/pdf/2308.12219v3.pdf) | Diffusion Language Models Can Perform Many Tasks with Scaling and Instruction-Finetuning | Контроль нескольких задач и инструкционного обучения диффузионного генератора. | S06 |
| [2310.05793v2](../../../../sdlc/.arxiv/pdf/2310.05793v2.pdf) | DiffuSeq-v2: Bridging Discrete and Continuous Text Spaces for Accelerated Seq2Seq Diffusion Models | DiffuSeq-v2. Какие ускорения зависят от связи непрерывного и дискретного представлений. | S10 |
| [2310.09930v1](../../../../sdlc/.arxiv/pdf/2310.09930v1.pdf) | FiLM: Fill-in Language Models for Any-Order Generation | FiLM. Проверить инфиллинг и влияние порядка заполнения на коротких примерах. | S08 |
| [2502.13917v2](../../../../sdlc/.arxiv/pdf/2502.13917v2.pdf) | TESS 2: A Large-Scale Generalist Diffusion Language Model | TESS 2. Сопоставить выбор представления и возможность переноса предобученных весов. | S09 |

## 4. Перенос, обучение и проектирование эксперимента

| arXiv | Публикация | Что проверить на GPT-R | Связь |
|---|---|---|---|
| [2410.14157v3](../../../../sdlc/.arxiv/pdf/2410.14157v3.pdf) | Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning | Выделить задачу планирования с проверяемым ответом и одинаковым декодирующим бюджетом. | S08 |
| [2504.12216v2](../../../../sdlc/.arxiv/pdf/2504.12216v2.pdf) | d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning | d1. Отложить RL до измеримой базовой точности и проверяемой награды. | S10 |
| [2505.19223v2](../../../../sdlc/.arxiv/pdf/2505.19223v2.pdf) | LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models | LLaDA 1.5. Оценка предпочтений при случайных масках. Контролировать дисперсию. | S10 |
| [2506.17298v1](../../../../sdlc/.arxiv/pdf/2506.17298v1.pdf) | Mercury: Ultra-Fast Language Models Based on Diffusion | Mercury. Продуктовый ориентир скорости и качества. Сравнивать с явно описанными условиями. | S08 |
| [2508.10875v3](../../../../sdlc/.arxiv/pdf/2508.10875v3.pdf) | A Survey on Diffusion Language Models | Обзор. Источник дополнительных ID и таксономии. Проверять первоисточник каждой формулы. | S00 |
| [2508.13148v2](../../../../sdlc/.arxiv/pdf/2508.13148v2.pdf) | MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language Models | MDPO. Измерять несовпадение обучающих и реально встречающихся масок. | S09 |
| [2510.06303v3](../../../../sdlc/.arxiv/pdf/2510.06303v3.pdf) | SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation | SDAR. Исследовать гибридные зависимости и перенос весов между режимами. | S10 |
| [2512.10858v3](../../../../sdlc/.arxiv/pdf/2512.10858v3.pdf) | Scaling Behavior of Discrete Diffusion Language Models | Сопоставить бюджеты, размер модели, количество обучающих токенов и число восстановлений. | S09 |
| [2512.15745v2](../../../../sdlc/.arxiv/pdf/2512.15745v2.pdf) | LLaDA2.0: Scaling Up Diffusion Language Models to 100B | LLaDA2.0. План перехода к блочному обучению и ограничения переноса с больших моделей. | S10 |
| [2601.14758v5](../../../../sdlc/.arxiv/pdf/2601.14758v5.pdf) | Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models | Проверить изменение функций слоёв после конверсии, провести послойную диагностику. | S09 |
| [2602.10314v2](../../../../sdlc/.arxiv/pdf/2602.10314v2.pdf) | Stop Training for the Worst: Progressive Unmasking Accelerates Masked Diffusion Training | PUMA. Прогрессивное раскрытие и сравнение эффективности по реально затраченным FLOPs. | S09 |
| [2603.22075v1](../../../../sdlc/.arxiv/pdf/2603.22075v1.pdf) | Autoregressive vs. Masked Diffusion Language Models: A Controlled Comparison | Контролируемый дизайн AR против masked diffusion. Одинаковые данные, валидация и бюджет. | S09 |
| [2603.22241v2](../../../../sdlc/.arxiv/pdf/2603.22241v2.pdf) | MemDLM: Memory-Enhanced DLM Training | MemDLM. Отделить механизм обучения с памятью от подстановки доступного факта в промпт. | S08 |
| [2604.26985v2](../../../../sdlc/.arxiv/pdf/2604.26985v2.pdf) | Simple Self-Conditioning Adaptation for Masked Diffusion Models | Self-conditioning. Учесть дополнительные вызовы модели и ветвление с остановленным градиентом. | S10 |
| [2605.06885v1](../../../../sdlc/.arxiv/pdf/2605.06885v1.pdf) | Don't Retrain, Align: Adapting Autoregressive LMs to Diffusion LMs via Representation Alignment | REPR-ALIGN. Проверить выравнивание представлений, посчитать стоимость учителя. | S09 |
| [2606.06712v1](../../../../sdlc/.arxiv/pdf/2606.06712v1.pdf) | Data-Efficient Autoregressive-to-Diffusion Language Models via On-Policy Distillation | On-policy distillation. Сравнить расход данных с расходом на генерацию учителем. | S09 |
| [2606.25331v1](../../../../sdlc/.arxiv/pdf/2606.25331v1.pdf) | Improved Large Language Diffusion Models | iLLaDA. Сверить улучшения со строгой базовой реализацией, вводить по одному. | S09 |
| [2607.02805v1](../../../../sdlc/.arxiv/pdf/2607.02805v1.pdf) | Training Hybrid Block Diffusion Language Models with Partial Bidirectionality | Частичная двунаправленность в гибридных блоках. Проверять отсутствие информации о будущем. | M6 |
| [2609.19868v1](../../../../sdlc/.arxiv/pdf/2609.19868v1.pdf) | Zarya: A Hybrid Autoregressive--Masked Diffusion Language Model with Flexible Training and Dual-Mode Inference | Zarya. Модель с двумя режимами. Проверить компромисс между сохранением AR и восстановлением. | S10 |
| [2609.35362v1](../../../../sdlc/.arxiv/pdf/2609.35362v1.pdf) | d-OPD: Future-Aware On-Policy Distillation for Block Diffusion Language Models | d-OPD. Явно различить условие учителя и видимый контекст ученика. | S10 |
| [2610.17590v2](../../../../sdlc/.arxiv/pdf/2610.17590v2.pdf) | Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models | Перепроверить утверждения о разнице в вычислительной стоимости. Нормировать по устройству и задаче. | S09 |
| [2610.40533v2](../../../../sdlc/.arxiv/pdf/2610.40533v2.pdf) | Homebrewed SLMs: Autoregressive and Masked Diffusion Language Models Built at Home for Portuguese | Малые модели. Выделить воспроизводимый пилот с ограниченным ресурсом. | S09 |
| [2610.41574v1](../../../../sdlc/.arxiv/pdf/2610.41574v1.pdf) | BYOD: Build Your Own DLM - Efficient Autoregressive-to-Diffusion Language Model Conversion | BYOD. Затраты на конверсию и малопараметрическое дообучение как запасной путь. | S09 |

## 5. Декодирование, ускорение, длина и внешние ориентиры

| arXiv | Публикация | Что проверить на GPT-R | Связь |
|---|---|---|---|
| [2410.06264v2](../../../../sdlc/.arxiv/pdf/2410.06264v2.pdf) | Think While You Generate: Discrete Diffusion with Planned Denoising | Планируемое удаление шума. Сравнить с независимым раскрытием на той же сетке. | S07 |
| [2410.21035v2](../../../../sdlc/.arxiv/pdf/2410.21035v2.pdf) | Beyond Autoregression: Fast LLMs via Self-Distillation Through Time | Дистилляция нескольких временных шагов в один. Оценить стоимость обучения и окупаемость. | S10 |
| [2502.06768v3](../../../../sdlc/.arxiv/pdf/2502.06768v3.pdf) | Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions | Диагностика порядка раскрытия. Сравнить случайный, фиксированный и по уверенности. | M5 |
| [2505.15781v1](../../../../sdlc/.arxiv/pdf/2505.15781v1.pdf) | dKV-Cache: The Cache for Diffusion Language Models | dKV-Cache. Локализовать ошибку устаревших представлений при изменении текста справа. | S10 |
| [2505.16933v2](../../../../sdlc/.arxiv/pdf/2505.16933v2.pdf) | LLaDA-V: Large Language Diffusion Models with Visual Instruction Tuning | LLaDA-V. Визуальное условие как отдельная модальность, вне первой версии. | S00 |
| [2505.22618v3](../../../../sdlc/.arxiv/pdf/2505.22618v3.pdf) | Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding | Fast-dLLM. Зависимость скорости от стратегии кэша и параллельного выбора позиций. | S10 |
| [2506.01928v5](../../../../sdlc/.arxiv/pdf/2506.01928v5.pdf) | Esoteric Language Models: A Family of Any-Order Diffusion LLMs | Any-order LM. Выделить тесты свободного порядка и дозаполнения. | S07 |
| [2506.06295v3](../../../../sdlc/.arxiv/pdf/2506.06295v3.pdf) | dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching | Адаптивное кэширование. Определить политику обновления и измерять отклонение логитов. | S10 |
| [2506.14429v3](../../../../sdlc/.arxiv/pdf/2506.14429v3.pdf) | LongLLaDA: Unlocking Long Context Capabilities in Diffusion LLMs | LongLLaDA. Измерить точность извлечения факта в разных частях контекста. | S08 |
| [2508.00819v2](../../../../sdlc/.arxiv/pdf/2508.00819v2.pdf) | Beyond Fixed: Training-Free Variable-Length Denoising for Diffusion Large Language Models | DAEDAL. Сравнить изменение длины с фиксированным окном и первым EOS. | S10 |
| [2508.14148v2](../../../../sdlc/.arxiv/pdf/2508.14148v2.pdf) | DPad: Efficient Diffusion Language Models with Suffix Dropout | DPad. Учитывать стоимость лишнего суффикса и корректность остановки. | S10 |
| [2509.26328v1](../../../../sdlc/.arxiv/pdf/2509.26328v1.pdf) | Fast-dLLM v2: Efficient Block-Diffusion LLM | Fast-dLLM v2. Проверить вклад блочной факторизации отдельно от кэша. | S10 |
| [2510.08666v3](../../../../sdlc/.arxiv/pdf/2510.08666v3.pdf) | dInfer: An Efficient Inference Framework for Diffusion Language Models | dInfer. Сравнить пакетную и одиночную скорость инференса, TTFT и латентность. | S10 |
| [2601.22527v2](../../../../sdlc/.arxiv/pdf/2601.22527v2.pdf) | ρ-EOS: Training-free Bidirectional Variable-Length Control for Masked Diffusion LLMs | Регулирование вероятности EOS. Оценить преждевременные и пропущенные окончания. | S07 |
| [2602.08676v3](../../../../sdlc/.arxiv/pdf/2602.08676v3.pdf) | LLaDA2.1: Speeding Up Text Diffusion via Token Editing | LLaDA2.1. Редактирование видимых токенов меняет инвариант копирования. Нужен отдельный режим. | S10 |
| [2604.06832v2](../../../../sdlc/.arxiv/pdf/2604.06832v2.pdf) | Fast-dVLM: Efficient Block-Diffusion VLM via Direct Conversion from Autoregressive VLM | Fast-dVLM. Граница применимости прямой конверсии в мультимодальной задаче. | S00 |
| [2605.23163v2](../../../../sdlc/.arxiv/pdf/2605.23163v2.pdf) | Fast-dDrive: Efficient Block-Diffusion VLM for Autonomous Driving | Fast-dDrive. Пример прикладного блочного VLM, фоновая работа. | S00 |
| [2606.02955v3](../../../../sdlc/.arxiv/pdf/2606.02955v3.pdf) | Fast-dLLM++: Fréchet Profile Decoding for Faster Diffusion LLM Inference | Fast-dLLM++. Проверить совместимость одновременно генерируемых токенов. | S10 |
| [2606.29275v1](../../../../sdlc/.arxiv/pdf/2606.29275v1.pdf) | Adaptive Block Diffusion: Resolving Training-Inference Mismatch in Diffusion Language Models | Различие тренировочных и инференсных блоков. Измерить на длинах вокруг границы. | S10 |
| [2612.13531v1](../../../../sdlc/.arxiv/pdf/2612.13531v1.pdf) | The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse | FoldBlock. Изолировать задачи с зависимостями через границу между соседними блоками. | M6 |
