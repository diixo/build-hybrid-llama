# Где искать код для 92 основных статей

Проверка от 26 декабря 2026 года. Найди ID или метод в таблицах ниже. Для задачи выбери вопрос из [плана чтения](ARXIV_SOURCES.md), открой фактическую версию PDF и сравни формулу с указанной функцией. Номера страниц считаются от первой страницы файла.

В [каталоге от 25 декабря](PAPER_TO_CODE.md) есть 63 связи. В 49 случаях адрес того же проекта удалось найти в PDF. Ещё для 18 работ вне каталога проверены README и исходный файл на фиксированном коммите. Они помечены словом **«Новая»**. В 11 случаях связь осталась неподтверждённой. Для них указано, что ещё проверить.

## Как читать таблицы

- **PDF** указывает страницы, где адрес совпал с проектом. Проверены текст и кликабельные ссылки на 2 254 страницах. «Каталог» означает связь из прежнего среза без прямого совпадения адреса в PDF. «Поиск» означает, что проект найден отдельно.
- **Проект** ведёт на README. У старых записей сохранены свидетельства из каталога. Среди них есть семейства моделей и обзоры. Чужой код не запускался.
- **Код** ведёт на строки конкретного коммита. Перед использованием сверь версию, лицензию, поддерживаемый режим и тест. Проверка ссылок не устанавливает воспроизводимость эксперимента.
- **Открытый вопрос** означает, что за эту проверку не удалось подтвердить подходящий проект. Поиск продолжать по мере надобности. Список из 1 053 кандидатов в [github_candidates.jsonl](github_candidates.jsonl) получен по метаданным отдельно.

Например, для S04 в D3PM на странице 23 упомянут репозиторий DDPM. Это код контрольной модели. Для прямого процесса D3PM открой `MaskDiffusion` из первой строки. Затем сравни MD4 и MDLM с [M3](../MATH.md) на двух примерах разной длины. Запиши в журнал, по каким позициям каждая реализация усредняет ошибку и какой тест различает варианты.

## 1. Обязательное ядро для первого эксперимента

| Ориентир | Статья | Где найден проект | Проект и код |
|---|---|---|---|
| M1 | [D3PM](../../../../sdlc/.arxiv/pdf/2107.03006v3.pdf) · 2107.03006v3 | Поиск | **Новая** · [google-research/google-research](https://github.com/google-research/google-research/blob/b58316bfe718ba898b4a6f332624186b17140061/d3pm/README.md) · [MaskDiffusion](https://github.com/google-research/google-research/blob/b58316bfe718ba898b4a6f332624186b17140061/d3pm/text/diffusion.py#L756). Поглощающая маска для текста. |
| M2 | [MD4](../../../../sdlc/.arxiv/pdf/2406.04329v4.pdf) · 2406.04329v4 | PDF, с. 1 | [google-deepmind/md4](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/README.md) · [diffusion_loss](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/md4/models/diffusion/md4.py#L203). Сопоставить вес ошибки с M2–M3. |
| M2 | [MDLM](../../../../sdlc/.arxiv/pdf/2406.07524v2.pdf) · 2406.07524v2 | PDF, с. 1 | [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/README.md#L1) · [_loss](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/diffusion.py#L896). Проверить знаменатель и усреднение по примерам в S04. |
| M2 | [RADD](../../../../sdlc/.arxiv/pdf/2406.03736v4.pdf) · 2406.03736v4 | PDF, с. 1, 11 | [ML-GSAI/RADD](https://github.com/ML-GSAI/RADD/blob/33fce537c0061118d72fa1d0f3de1cef90bf1d56/README.md#L3) |
| S09 | [SMDM](../../../../sdlc/.arxiv/pdf/2410.18514v3.pdf) · 2410.18514v3 | PDF, с. 1 | [ML-GSAI/SMDM](https://github.com/ML-GSAI/SMDM/blob/583aa4716d17728dbb825aec6c24a121164d616a/README.md#L3) |
| M3 | [LLaDA](../../../../sdlc/.arxiv/pdf/2502.09992v3.pdf) · 2502.09992v3 | [Сайт из PDF, с. 1](https://ml-gsai.github.io/LLaDA-demo/) | [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/README.md#L2) · [generate](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py#L95). Проверить неизменность префикса и число раскрытых позиций в S07. |
| M4 | [DiffuLLaMA](../../../../sdlc/.arxiv/pdf/2410.17891v3.pdf) · 2410.17891v3 | PDF, с. 1 | [HKUNLP/DiffuLLaMA](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/README.md#L8) · [compute_loss](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/LLaMA-Factory/src/llamafactory/train/ddm/trainer.py#L73). Сверить позиции логитов при конверсии по M4. |
| S05 | [Dream](../../../../sdlc/.arxiv/pdf/2508.15487v1.pdf) · 2508.15487v1 | PDF, с. 1 | [DreamLM/Dream](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/README.md#L3) |
| M4 | [dLLM](../../../../sdlc/.arxiv/pdf/2602.22661v1.pdf) · 2602.22661v1 | PDF, с. 1, 3, 7, 8 | [ZHZisZZ/dllm](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/README.md#L9) |
| M6 | [BD3-LM](../../../../sdlc/.arxiv/pdf/2503.09573v3.pdf) · 2503.09573v3 | PDF, с. 1 | [kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/README.md#L1) · [q_xt](https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/diffusion.py#L502). Проверить область порчи внутри блока по M6. |
| M5 | [Точность выборки](../../../../sdlc/.arxiv/pdf/2409.02908v6.pdf) · 2409.02908v6 | Открытый вопрос | На с. 33 упомянут MDLM. Отдельная реализация эксперимента с категориальной выборкой не подтверждена. |
| S09 | [Дисперсия градиента](../../../../sdlc/.arxiv/pdf/2511.18159v2.pdf) · 2511.18159v2 | Открытый вопрос | На с. 1 обещан [StableDLLM](https://github.com/Qwen-Applications/StableDLLM). При проверке GitHub API вернул 404. Проверить публикацию повторно перед S09. |

## 2. Математические основания и границы применимости

| Ориентир | Статья | Где найден проект | Проект и код |
|---|---|---|---|
| M1 | [Неравновесная термодинамика](../../../../sdlc/.arxiv/pdf/1503.03585v8.pdf) · 1503.03585v8 | PDF, с. 8 | **Новая** · [Sohl-Dickstein/Diffusion-Probabilistic-Models](https://github.com/Sohl-Dickstein/Diffusion-Probabilistic-Models/blob/de92b574f9daa730e7db242c4db3137e4a65489a/README.md) · [generate_beta_arr](https://github.com/Sohl-Dickstein/Diffusion-Probabilistic-Models/blob/de92b574f9daa730e7db242c4db3137e4a65489a/model.py#L81). Расписание шума для непрерывной модели. |
| S00 | [NCSN](../../../../sdlc/.arxiv/pdf/1907.05600v3.pdf) · 1907.05600v3 | PDF, с. 14 | **Новая** · [ermongroup/ncsn](https://github.com/ermongroup/ncsn/blob/7f27f4a16471d20a0af3be8b8b4c2ec57c8a0bc1/README.md) · [anneal_dsm_score_estimation](https://github.com/ermongroup/ncsn/blob/7f27f4a16471d20a0af3be8b8b4c2ec57c8a0bc1/losses/dsm.py#L29). Обучение на нескольких уровнях шума. |
| M1 | [DDPM](../../../../sdlc/.arxiv/pdf/2006.11239v2.pdf) · 2006.11239v2 | PDF, с. 1 | [hojonathanho/diffusion](https://github.com/hojonathanho/diffusion/blob/master/README.md#L5) |
| S10 | [DDIM](../../../../sdlc/.arxiv/pdf/2010.02502v4.pdf) · 2010.02502v4 | Поиск | **Новая** · [ermongroup/ddim](https://github.com/ermongroup/ddim/blob/e8df66cf02e457719930748b5c26e37e3126dfdd/README.md) · [generalized_steps](https://github.com/ermongroup/ddim/blob/e8df66cf02e457719930748b5c26e37e3126dfdd/functions/denoising.py#L10). Сопоставить число шагов DDIM и DDPM. |
| S00 | [Score-SDE](../../../../sdlc/.arxiv/pdf/2011.13456v2.pdf) · 2011.13456v2 | Каталог | [yang-song/score_sde_pytorch](https://github.com/yang-song/score_sde_pytorch/blob/main/README.md#L1) |
| M1 | [Multinomial Diffusion](../../../../sdlc/.arxiv/pdf/2102.05379v3.pdf) · 2102.05379v3 | Каталог | [ehoogeboom/multinomial_diffusion](https://github.com/ehoogeboom/multinomial_diffusion/blob/main/README.md#L9) |
| M5 | [CTMC](../../../../sdlc/.arxiv/pdf/2205.14987v2.pdf) · 2205.14987v2 | PDF, с. 37, 42 | **Новая** · [andrew-cr/tauLDR](https://github.com/andrew-cr/tauLDR/blob/9a567df1a4067ba1708d8d4d066cc6a737158f23/readme.md) · [TauLeaping](https://github.com/andrew-cr/tauLDR/blob/9a567df1a4067ba1708d8d4d066cc6a737158f23/lib/sampling/sampling.py#L31). Обратный процесс в непрерывном времени. |
| M5 | [Репараметризация](../../../../sdlc/.arxiv/pdf/2302.05737v3.pdf) · 2302.05737v3 | Каталог | [HKUNLP/reparam-discrete-diffusion](https://github.com/HKUNLP/reparam-discrete-diffusion/blob/main/README.md#L3) |
| M2 | [SEDD](../../../../sdlc/.arxiv/pdf/2310.16834v3.pdf) · 2310.16834v3 | PDF, с. 1 | [louaaron/Score-Entropy-Discrete-Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/README.md#L5) |
| S10 | [Discrete Guidance](../../../../sdlc/.arxiv/pdf/2406.01572v4.pdf) · 2406.01572v4 | PDF, с. 11 | **Новая** · [hnisonoff/discrete_guidance](https://github.com/hnisonoff/discrete_guidance/blob/2e23bbd901e92721d2fb9d4fcbfc4a9700a928ef/README.md) · [_adjust_hat_R_t_z_start_t_vec](https://github.com/hnisonoff/discrete_guidance/blob/2e23bbd901e92721d2fb9d4fcbfc4a9700a928ef/applications/cifar10/managers/discrete_diffusion_manager.py#L711). Коррекция интенсивностей. Пример на CIFAR-10. |
| S00 | [Discrete Flow Matching](../../../../sdlc/.arxiv/pdf/2407.15595v2.pdf) · 2407.15595v2 | Открытый вопрос | Смежный [дискретный решатель](https://github.com/facebookresearch/flow_matching/blob/6a91fa8fb7f2146c8685b1b90ad67c8de52c0276/flow_matching/solver/discrete_solver.py#L97) относится к библиотеке с другим ID 2412.06264. Авторская пара не подтверждена. |
| S00 | [Энергетическая модель](../../../../sdlc/.arxiv/pdf/2410.21357v4.pdf) · 2410.21357v4 | PDF, с. 1 | [MinkaiXu/Energy-Diffusion-LLM](https://github.com/MinkaiXu/Energy-Diffusion-LLM/blob/main/README.md#L4) |
| S00 | [DUO](../../../../sdlc/.arxiv/pdf/2506.10892v3.pdf) · 2506.10892v3 | Каталог | [s-sahoo/duo](https://github.com/s-sahoo/duo/blob/main/README.md#L7) |
| S10 | [Семплеры DUO](../../../../sdlc/.arxiv/pdf/2602.21185v2.pdf) · 2602.21185v2 | Каталог | [s-sahoo/duo](https://github.com/s-sahoo/duo/blob/main/README.md#L25) |
| S08 | [Оценка правдоподобия](../../../../sdlc/.arxiv/pdf/2603.01367v3.pdf) · 2603.01367v3 | PDF, с. 1, 10, 34 | [kuleshov-group/duel](https://github.com/kuleshov-group/duel/blob/main/README.md#L9) |

## 3. Основа GPT-R, предшественники и альтернативные пространства

| Ориентир | Статья | Где найден проект | Проект и код |
|---|---|---|---|
| S03 | [Transformer](../../../../sdlc/.arxiv/pdf/1706.03762v7.pdf) · 1706.03762v7 | PDF, с. 10 | **Новая** · [tensorflow/tensor2tensor](https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/README.md) · [Transformer](https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/models/transformer.py#L186). Сопоставить маски энкодера и декодера. |
| S09 | [BERT](../../../../sdlc/.arxiv/pdf/1810.04805v2.pdf) · 1810.04805v2 | PDF, с. 2 | [google-research/bert](https://github.com/google-research/bert/blob/master/README.md#L191) |
| S08 | [Transformer-XL](../../../../sdlc/.arxiv/pdf/1901.02860v3.pdf) · 1901.02860v3 | PDF, с. 1 | **Новая** · [kimiyoung/transformer-xl](https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/README.md) · [forward](https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/pytorch/mem_transformer.py#L218). Относительные позиции и память сегментов. |
| S07 | [Mask-Predict](../../../../sdlc/.arxiv/pdf/1904.09324v2.pdf) · 1904.09324v2 | PDF, с. 1 | **Новая** · [facebookresearch/Mask-Predict](https://github.com/facebookresearch/Mask-Predict/blob/11c753526ebbbf5b946d1305a613b830f4f29232/README.md) · [select_worst](https://github.com/facebookresearch/Mask-Predict/blob/11c753526ebbbf5b946d1305a613b830f4f29232/fairseq/strategies/mask_predict.py#L61). Как выбирать токены для повторного маскирования. |
| S00 | [BART](../../../../sdlc/.arxiv/pdf/1910.13461v1.pdf) · 1910.13461v1 | Поиск | **Новая** · [facebookresearch/fairseq](https://github.com/facebookresearch/fairseq/blob/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/bart/README.md) · [BARTModel](https://github.com/facebookresearch/fairseq/blob/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/fairseq/models/bart/model.py#L26). Сравнить с отдельными энкодером и декодером. |
| S02 | [Варианты GLU](../../../../sdlc/.arxiv/pdf/2002.05202v1.pdf) · 2002.05202v1 | Открытый вопрос | Для GLU проверить вариант активации и форму весов на самом GPT-R. |
| S03 | [RoFormer](../../../../sdlc/.arxiv/pdf/2104.09864v5.pdf) · 2104.09864v5 | PDF, с. 2 | **Новая** · [ZhuiyiTechnology/roformer](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/README.md) · [ArticleCompletion](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/test_roformer_gpt.py#L24). Пример вызова RoFormer. Формулы RoPE приведены в README. |
| S09 | [LoRA](../../../../sdlc/.arxiv/pdf/2106.09685v2.pdf) · 2106.09685v2 | PDF, с. 1 | **Новая** · [microsoft/LoRA](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/README.md) · [Linear](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib/layers.py#L90). Размеры низкоранговых матриц и число параметров. |
| S00 | [Latent Diffusion](../../../../sdlc/.arxiv/pdf/2112.10752v2.pdf) · 2112.10752v2 | PDF, с. 1, 2, 23 | [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion/blob/main/README.md#L2) |
| M5 | [MaskGIT](../../../../sdlc/.arxiv/pdf/2202.04200v1.pdf) · 2202.04200v1 | Каталог | [google-research/maskgit](https://github.com/google-research/maskgit/blob/main/README.md#L7) |
| S00 | [Diffusion-LM](../../../../sdlc/.arxiv/pdf/2205.14217v1.pdf) · 2205.14217v1 | PDF, с. 1 | [XiangLi1999/Diffusion-LM](https://github.com/XiangLi1999/Diffusion-LM/blob/main/README.md#L3) |
| S06 | [DiffuSeq](../../../../sdlc/.arxiv/pdf/2210.08933v3.pdf) · 2210.08933v3 | PDF, с. 1 | [Shark-NLP/DiffuSeq](https://github.com/Shark-NLP/DiffuSeq/blob/main/README.md#L3) |
| S10 | [SSD-LM](../../../../sdlc/.arxiv/pdf/2210.17432v2.pdf) · 2210.17432v2 | PDF, с. 1 | **Новая** · [xhan77/ssd-lm](https://github.com/xhan77/ssd-lm/blob/c0b67612c27928350aa073b303bc9df3a0e87f28/README.md) · [get_time_variables](https://github.com/xhan77/ssd-lm/blob/c0b67612c27928350aa073b303bc9df3a0e87f28/ssd_model_train.py#L79). Сравнить расписание шума с дискретной маской. |
| S05 | [DiffusionBERT](../../../../sdlc/.arxiv/pdf/2211.15029v2.pdf) · 2211.15029v2 | PDF, с. 1 | [Hzfinfdu/Diffusion-BERT](https://github.com/Hzfinfdu/Diffusion-BERT/blob/main/README.md#L5) |
| S00 | [DiT](../../../../sdlc/.arxiv/pdf/2212.09748v2.pdf) · 2212.09748v2 | Каталог | [facebookresearch/DiT](https://github.com/facebookresearch/DiT/blob/main/README.md#L3) |
| S02 | [LLaMA](../../../../sdlc/.arxiv/pdf/2302.13971v1.pdf) · 2302.13971v1 | PDF, с. 1 | **Новая** · [meta-llama/llama](https://github.com/meta-llama/llama/blob/689c7f261b9c5514636ecc3c5fefefcbb3e6eed7/README.md) · [apply_rotary_emb](https://github.com/meta-llama/llama/blob/689c7f261b9c5514636ecc3c5fefefcbb3e6eed7/llama/model.py#L132). Ссылка из PDF перенаправляет на более поздний код семейства Llama. Соответствие исходной версии LLaMA не подтверждено. |
| S10 | [TESS](../../../../sdlc/.arxiv/pdf/2305.08379v2.pdf) · 2305.08379v2 | PDF, с. 1 | [allenai/tess-diffusion](https://github.com/allenai/tess-diffusion/blob/main/README.md) |
| S08 | [PLAiD](../../../../sdlc/.arxiv/pdf/2305.18619v1.pdf) · 2305.18619v1 | PDF, с. 1 | [igul222/plaid](https://github.com/igul222/plaid/blob/main/README.md#L1) |
| S06 | [DiffusionLLM](../../../../sdlc/.arxiv/pdf/2308.12219v3.pdf) · 2308.12219v3 | PDF, с. 1 | [yegcjs/diffusionllm](https://github.com/yegcjs/diffusionllm/blob/main/README.md#L3) |
| S10 | [DiffuSeq-v2](../../../../sdlc/.arxiv/pdf/2310.05793v2.pdf) · 2310.05793v2 | PDF, с. 1, 3, 8 | [Shark-NLP/DiffuSeq](https://github.com/Shark-NLP/DiffuSeq/blob/main/README.md#L4) |
| S08 | [FiLM](../../../../sdlc/.arxiv/pdf/2310.09930v1.pdf) · 2310.09930v1 | PDF, с. 1 | [shentianxiao/FiLM](https://github.com/shentianxiao/FiLM/blob/main/README.md#L3) |
| S09 | [TESS 2](../../../../sdlc/.arxiv/pdf/2502.13917v2.pdf) · 2502.13917v2 | PDF, с. 1 | [hamishivi/tess-2](https://github.com/hamishivi/tess-2/blob/main/README.md#L3) |

## 4. Перенос, обучение и проектирование эксперимента

| Ориентир | Статья | Где найден проект | Проект и код |
|---|---|---|---|
| S08 | [Планирование](../../../../sdlc/.arxiv/pdf/2410.14157v3.pdf) · 2410.14157v3 | PDF, с. 1 | [HKUNLP/diffusion-vs-ar](https://github.com/HKUNLP/diffusion-vs-ar/blob/main/README.md#L4) |
| S10 | [d1](../../../../sdlc/.arxiv/pdf/2504.12216v2.pdf) · 2504.12216v2 | PDF, с. 17, 19 | [dllm-reasoning/d1](https://github.com/dllm-reasoning/d1/blob/main/README.md#L19) |
| S10 | [LLaDA 1.5](../../../../sdlc/.arxiv/pdf/2505.19223v2.pdf) · 2505.19223v2 | Открытый вопрос | Для LLaDA 1.5 искать именно обучение VRPO. Базовый генератор LLaDA не подтверждает этот этап. |
| S08 | [Mercury](../../../../sdlc/.arxiv/pdf/2506.17298v1.pdf) · 2506.17298v1 | Открытый вопрос | Mercury использовать для сравнения метрик. Открытый тренер не подтверждён. |
| S00 | [Обзор DLM](../../../../sdlc/.arxiv/pdf/2508.10875v3.pdf) · 2508.10875v3 | PDF, с. 1 | [VILA-Lab/Awesome-DLMs](https://github.com/VILA-Lab/Awesome-DLMs/blob/main/README.md#L4) · Указатель литературы. |
| S09 | [MDPO](../../../../sdlc/.arxiv/pdf/2508.13148v2.pdf) · 2508.13148v2 | PDF, с. 1 | [autonomousvision/mdpo](https://github.com/autonomousvision/mdpo/blob/main/README.md#L2) |
| S10 | [SDAR](../../../../sdlc/.arxiv/pdf/2510.06303v3.pdf) · 2510.06303v3 | PDF, с. 1 | [JetAstra/SDAR](https://github.com/JetAstra/SDAR/blob/main/README.md#L7) |
| S09 | [Масштабирование DLM](../../../../sdlc/.arxiv/pdf/2512.10858v3.pdf) · 2512.10858v3 | PDF, с. 1 | **Новая** · [dvruette/gidd-easydel](https://github.com/dvruette/gidd-easydel/blob/6525e88f9be3b1af5bc1ead83cecfcf7d282de1e/README.md) · [compute_loss](https://github.com/dvruette/gidd-easydel/blob/6525e88f9be3b1af5bc1ead83cecfcf7d282de1e/gidd_easydel/diffusion_trainer/_fn.py#L52). Сравнить нормировку для разных видов шума. |
| S10 | [LLaDA 2.0](../../../../sdlc/.arxiv/pdf/2512.15745v2.pdf) · 2512.15745v2 | Каталог | [inclusionAI/LLaDA2.0](https://github.com/inclusionAI/LLaDA2.0/blob/main/README.md#L85) |
| S09 | [Механизм конверсии](../../../../sdlc/.arxiv/pdf/2601.14758v5.pdf) · 2601.14758v5 | Открытый вопрос | Для анализа слоёв искать код измерений до и после конверсии. |
| S09 | [PUMA](../../../../sdlc/.arxiv/pdf/2602.10314v2.pdf) · 2602.10314v2 | PDF, с. 1 | [JaeyeonKim01/PUMA](https://github.com/JaeyeonKim01/PUMA/blob/main/README.md#L8) |
| S09 | [Сравнение AR и MDM](../../../../sdlc/.arxiv/pdf/2603.22075v1.pdf) · 2603.22075v1 | PDF, с. 1, 2, 9 | [caiovicentino/arche](https://github.com/caiovicentino/arche/blob/main/README.md) |
| S08 | [MemDLM](../../../../sdlc/.arxiv/pdf/2603.22241v2.pdf) · 2603.22241v2 | Каталог | [JarvisPei/MemDLM](https://github.com/JarvisPei/MemDLM/blob/main/README.md#L6) |
| S10 | [Self-conditioning](../../../../sdlc/.arxiv/pdf/2604.26985v2.pdf) · 2604.26985v2 | Открытый вопрос | Для self-conditioning сверить передачу предсказаний между шагами. |
| S09 | [REPR-ALIGN](../../../../sdlc/.arxiv/pdf/2605.06885v1.pdf) · 2605.06885v1 | PDF, с. 1 | [pengzhangzhi/Open-dLLM](https://github.com/pengzhangzhi/Open-dLLM/blob/main/README.md#L12) |
| S09 | [OPDLM](../../../../sdlc/.arxiv/pdf/2606.06712v1.pdf) · 2606.06712v1 | PDF, с. 1 | **Новая** · [divelab/OPDLM](https://github.com/divelab/OPDLM/blob/3bb8bf60a882131aedccf43575f896be95eda0f0/README.md) · [main](https://github.com/divelab/OPDLM/blob/3bb8bf60a882131aedccf43575f896be95eda0f0/convert_qwen_to_bd3lm.py#L31). Преобразование Qwen в BD3-LM. Проверить перенос весов. |
| S09 | [iLLaDA](../../../../sdlc/.arxiv/pdf/2606.25331v1.pdf) · 2606.25331v1 | PDF, с. 1 | [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/README.md#L7) |
| M6 | [Гибридные блоки](../../../../sdlc/.arxiv/pdf/2607.02805v1.pdf) · 2607.02805v1 | Открытый вопрос | Проверить маску частичной двунаправленности. [HybridDiffusion](https://github.com/yuchen-zhu-zyc/HybridDiffusion/blob/6ca547aebb72bfe897e80e0a683c776789e5f38c/README.md) указывает другой ID 2606.01774. |
| S10 | [Zarya](../../../../sdlc/.arxiv/pdf/2609.19868v1.pdf) · 2609.19868v1 | PDF, с. 1 | **Новая** · [ai-forever/zarya](https://github.com/ai-forever/zarya/blob/8ec4d772081a7d7a734a5cc23d0e65f31eea67d0/README.md) · [NFEs](https://github.com/ai-forever/zarya/blob/8ec4d772081a7d7a734a5cc23d0e65f31eea67d0/train.py#L89). Учёт вызовов модели для сравнения режимов. |
| S10 | [d-OPD](../../../../sdlc/.arxiv/pdf/2609.35362v1.pdf) · 2609.35362v1 | PDF, с. 1 | [mit-han-lab/d-OPD](https://github.com/mit-han-lab/d-OPD/blob/main/README.md) |
| S09 | [Бюджет обучения](../../../../sdlc/.arxiv/pdf/2610.17590v2.pdf) · 2610.17590v2 | [Сайт из PDF, с. 1](https://guanghanwang.com/dlm-scaling) | **Новая** · [amazon-science/dlm-scaling](https://github.com/amazon-science/dlm-scaling/blob/ee18651d3dbf99ea3de9379ce84c77037fbe7efe/README.md) · [forward_process](https://github.com/amazon-science/dlm-scaling/blob/ee18651d3dbf99ea3de9379ce84c77037fbe7efe/pretrain/train_mdm.py#L176). Сверить зашумление при сравнении бюджетов AR и MDM. |
| S09 | [Малые модели](../../../../sdlc/.arxiv/pdf/2610.40533v2.pdf) · 2610.40533v2 | PDF, с. 1, 30 | [pcbrom/homebrewed-slms](https://github.com/pcbrom/homebrewed-slms/blob/main/README.md#L3) |
| S09 | [BYOD](../../../../sdlc/.arxiv/pdf/2610.41574v1.pdf) · 2610.41574v1 | PDF, с. 1, 10, 15 | [RuurdKuiper/BYOD](https://github.com/RuurdKuiper/BYOD/blob/main/README.md) |

## 5. Декодирование, ускорение, длина и внешние ориентиры

| Ориентир | Статья | Где найден проект | Проект и код |
|---|---|---|---|
| S07 | [DDPD](../../../../sdlc/.arxiv/pdf/2410.06264v2.pdf) · 2410.06264v2 | PDF, с. 1, 11 | [liusulin/DDPD](https://github.com/liusulin/DDPD/blob/main/README.md#L2) |
| S10 | [SDTT](../../../../sdlc/.arxiv/pdf/2410.21035v2.pdf) · 2410.21035v2 | Каталог | [jdeschena/sdtt](https://github.com/jdeschena/sdtt/blob/main/README.md#L1) |
| M5 | [Порядок раскрытия](../../../../sdlc/.arxiv/pdf/2502.06768v3.pdf) · 2502.06768v3 | Открытый вопрос | Сторонний [mdm-adaptive-inference](https://github.com/NeelM47/mdm-adaptive-inference) требует отдельной проверки реализации и авторства. |
| S10 | [dKV-Cache](../../../../sdlc/.arxiv/pdf/2505.15781v1.pdf) · 2505.15781v1 | PDF, с. 1 | [horseee/dKV-Cache](https://github.com/horseee/dKV-Cache/blob/main/README.md#L11) |
| S00 | [LLaDA-V](../../../../sdlc/.arxiv/pdf/2505.16933v2.pdf) · 2505.16933v2 | Каталог | [ML-GSAI/LLaDA-V](https://github.com/ML-GSAI/LLaDA-V/blob/main/README.md#L2) |
| S10 | [Fast-dLLM](../../../../sdlc/.arxiv/pdf/2505.22618v3.pdf) · 2505.22618v3 | PDF, с. 1 | [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/README.md#L3) |
| S07 | [Any-order LM](../../../../sdlc/.arxiv/pdf/2506.01928v5.pdf) · 2506.01928v5 | Каталог | [s-sahoo/Eso-LMs](https://github.com/s-sahoo/Eso-LMs/blob/main/README.md#L1) |
| S10 | [Кэш](../../../../sdlc/.arxiv/pdf/2506.06295v3.pdf) · 2506.06295v3 | PDF, с. 1 | [maomaocun/dLLM-cache](https://github.com/maomaocun/dLLM-cache/blob/main/README.md#L3) |
| S08 | [LongLLaDA](../../../../sdlc/.arxiv/pdf/2506.14429v3.pdf) · 2506.14429v3 | PDF, с. 1 | [OpenMOSS/LongLLaDA](https://github.com/OpenMOSS/LongLLaDA/blob/main/README.md#L7) |
| S10 | [DAEDAL](../../../../sdlc/.arxiv/pdf/2508.00819v2.pdf) · 2508.00819v2 | PDF, с. 1 | [Li-Jinsong/DAEDAL](https://github.com/Li-Jinsong/DAEDAL/blob/main/README.md#L27) |
| S10 | [DPad](../../../../sdlc/.arxiv/pdf/2508.14148v2.pdf) · 2508.14148v2 | PDF, с. 1 | [Crys-Chen/DPad](https://github.com/Crys-Chen/DPad/blob/main/README.md#L514) |
| S10 | [Fast-dLLM v2](../../../../sdlc/.arxiv/pdf/2509.26328v1.pdf) · 2509.26328v1 | PDF, с. 1 | [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/README.md#L4) |
| S10 | [dInfer](../../../../sdlc/.arxiv/pdf/2510.08666v3.pdf) · 2510.08666v3 | PDF, с. 1, 2 | [inclusionAI/dInfer](https://github.com/inclusionAI/dInfer/blob/master/README.md#L9) |
| S07 | [Управление EOS](../../../../sdlc/.arxiv/pdf/2601.22527v2.pdf) · 2601.22527v2 | PDF, с. 1 | [yjyddq/rho-EOS](https://github.com/yjyddq/rho-EOS/blob/main/README.md#L21) |
| S10 | [LLaDA 2.1](../../../../sdlc/.arxiv/pdf/2602.08676v3.pdf) · 2602.08676v3 | Каталог | [inclusionAI/LLaDA2.0](https://github.com/inclusionAI/LLaDA2.0/blob/main/README.md#L76) |
| S00 | [Fast-dVLM](../../../../sdlc/.arxiv/pdf/2604.06832v2.pdf) · 2604.06832v2 | PDF, с. 1 | [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/README.md#L5) |
| S00 | [Fast-dDrive](../../../../sdlc/.arxiv/pdf/2605.23163v2.pdf) · 2605.23163v2 | PDF, с. 1 | [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/README.md#L6) |
| S10 | [Fast-dLLM++](../../../../sdlc/.arxiv/pdf/2606.02955v3.pdf) · 2606.02955v3 | PDF, с. 1 | [Ringo-Star/FastdLLM_plusplus](https://github.com/Ringo-Star/FastdLLM_plusplus/blob/main/README.md#L5) |
| S10 | [Adaptive Block Diffusion](../../../../sdlc/.arxiv/pdf/2606.29275v1.pdf) · 2606.29275v1 | Открытый вопрос | Искать сравнение масок блока при обучении и генерации. |
| M6 | [FoldBlock](../../../../sdlc/.arxiv/pdf/2612.13531v1.pdf) · 2612.13531v1 | PDF, с. 1 | [Perseus037/FoldBlock](https://github.com/Perseus037/FoldBlock/blob/main/README.md#L14) |
