---
name: napkin-clone-next-to-the-repo
description: Клон napkin/ (движок mavizao для Ryzen AI 395/gfx1151) лежит в корне рядом с gufo/ и скрыт той же строкой .gitignore, поэтому glob и grep по нему молчат; его BENCHMARKS.md - числа 395 на 93 W с выгрузкой на NPU, а не наш Vulkan-путь
type: reference
category: tool_experience
keywords:
  - "mavizao/napkin"
  - "napkin/BENCHMARKS.md"
  - "клон в корне скрыт .gitignore - glob молчит"
  - "XDNA 2 NPU вне llama.cpp"
  - "93 W SPL с выгрузкой на NPU"
usage_scenarios:
  - "сравнить наши tok/s с чужим движком на 395"
  - "найти документы в игнорируемом клоне"
  - "оценить чужой метод замера перед спором"
---

Клон `napkin/` (https://github.com/mavizao/napkin) лежит в корне репозитория рядом с `gufo/` и скрыт той же правкой
`.gitignore` (`/gufo/`, `/napkin/`), поэтому glob и grep по нему возвращают пусто, хотя файлы на диске есть. Искать в
нём - прямым путём через `read_file`, либо `git -C napkin grep`, либо `Select-String`.

Это **самостоятельный движок** вывода LLM на AMD Ryzen AI APU (`gfx1151` - наш 395, `gfx1150`/`gfx1152`): свои GPU-ядра,
свой загрузчик весов и планировщик, прямо в README заявлено «does not wrap llama.cpp, vLLM or PyTorch», плюс путь на
XDNA 2 NPU. Модельный ряд пересекается с нашим чекпойнтом: `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, `Mistral 5 Nano`.
Документы: `README.md`, `BENCHMARKS.md` (Windows Cold/Hot/Follow-up, `--eco-mode` с лимитом 36 W и температурами),
`ARCHITECTURE.md`, `docs/GUIDE.md`, история чисел - `benchmarks/HISTORY.md`. Клон снят 30.12.2026, HEAD `1b796d0`
(v2.10.0).

**Why:** их числа выглядят как «движок на 395», но это другой движок при 93 W SPL с активной выгрузкой плотных и MoE
проекций на NPU, тогда как наши замеры - Vulkan-путь llama.cpp на одном GPU. Ставить их в один ряд с нашими tok/s можно
только назвав это; полезны они как верхняя оценка того, что даёт чужая схема (и как образец метода - у них тоже медиана
двух симметричных A-B-B-A прогонов из четырёх ног, и проверка совпадения токенов через SHA-256).

**Как применять:** прежде чем цитировать их таблицу, смотреть шапку - версия движка, модель, лимит мощности, ОС,
активен ли NPU, и «Cold/Hot/Follow-up» (у них Follow-up - это +100 токена после 32k, а не наш возврат к слоту). Числа
из прозы и из таблицы у них, как и у gufo, могут относиться ко всей сборке, а не к одной правке.
