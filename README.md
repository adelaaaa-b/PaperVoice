# PaperVoice：语音匿名化论文复现与实验系统

PaperVoice 复现 Champion 等人在 Interspeech 2022 发表的论文 [*Are disentangled representations all you need to build speaker anonymization systems?*](https://www.isca-archive.org/interspeech_2022/pierre22_interspeech.pdf)。项目围绕论文将语音内容、基频和说话人身份分开处理的思路，实现语音匿名化推理，并用固定语料和评价协议检验语音内容保留与身份保护效果。

本项目完成三项工作：

1. **论文方法复现**：实现无向量量化与 48 码字向量量化两种匿名化条件；在后者基础上加入 15 dB 基频扰动；统一音频预处理、推理、语音识别、声纹验证和统计流程。
2. **前后端系统**：提供浏览器录音与文件上传、三种目标声音预听、转换进度、原音与结果对比、下载和近期记录管理。后端处理会话、任务、音频文件和推理。
3. **主实验与加分实验**：完成 40 人四条件主实验；研究多条匿名语音聚合后的身份风险；在独立语料上验证文字重合成、音高模板和停顿压缩的组合方案，再用消融分析确认有效步骤。

## 1. 复现内容与系统结构

论文方法从输入语音中提取内容表征与基频，结合指定的目标说话人条件合成匿名语音。PaperVoice 将这一流程封装为可供网页和实验脚本共用的推理核心。无量化、VQ48 和基频扰动条件使用同一套音频处理与评价模块，实验差别由固定配置和条件参数决定。

```text
浏览器录音 / WAV、FLAC 上传
        ↓
前端：音频检查、声音选择、任务状态、试听和下载
        ↓  /api/v2
后端：会话与工作区、任务队列、资源校验
        ↓
音频预处理 → 内容与基频提取 → 目标声音条件 → 匿名语音合成
        ↓
匿名 WAV 与任务记录

实验路径：固定语料与协议 → 批量推理 → 语音识别 / 声纹评分
          → WER、EER、配对区间与证据核验
```

| 部分 | 负责的工作 |
| --- | --- |
| 网页前端 | 录音或上传、选择目标声音、查看转换进度、对比播放、下载和管理近期记录；录音在浏览器内编码为 WAV。 |
| 后端接口 | 通过 `/api/v2` 提供预设、工作区、任务和结果访问；管理会话隔离、任务状态、持久化及到期清理。 |
| 推理核心 | 检查音频和权重，提取内容及基频，使用目标说话人条件生成并保存匿名语音。 |
| 实验评价 | 固定样本、生成试验对、计算 WER 与 EER、执行配对统计，并核验逐条结果。语音识别评价由独立本地进程完成。 |

网页默认使用 VQ48，三种可选声音是交互预设；主实验使用固定目标说话人 `6081`。网页交互和批量实验共用核心实现，实验结果按各自的协议解释。

## 2. 安装与启动

运行环境为 Python 3.10。请在项目根目录执行命令。首次安装需要联网取得固定版本的推理代码及实验语料；权重下载包约 5.5 GB，全量实验还需要为语料和中间结果预留空间。权重校验分别给出 macOS、Linux 和 Windows 命令；后续安装与实验命令按 macOS/Linux shell 书写。当前推理与实验代码使用 POSIX 文件锁、信号及虚拟环境路径，原生 Windows 仅适用下面的权重校验步骤。模型、语料、生成音频和实验逐条证据分别保存在 `models/`、`data/`、`outputs/` 等本地目录。

### 2.1 权重

项目所需权重与配套配置文件：[百度网盘下载](https://pan.baidu.com/s/1BQFzr-3dLAXJgb_mTaGBfQ)，提取码 `3t8k`。

下载包包含网页、主实验和加分实验使用的 22 个权重及配置文件，以及 `SHA256SUMS.txt`。在下载包根目录校验；全部条目显示 `OK` 后暂存下载包。先执行下一节的 `tools/bootstrap_source.py`，再将下载包中的 `models/` 和 `third_party/` 按原目录层级复制到 PaperVoice 项目根目录。下载包不包含 LibriSpeech 与 VCTK 语料。

```bash
# macOS
shasum -a 256 -c SHA256SUMS.txt

# Linux
sha256sum -c SHA256SUMS.txt
```

Windows PowerShell：

```powershell
Get-Content .\SHA256SUMS.txt | ForEach-Object {
    if ($_ -match '^([0-9a-fA-F]{64})\s+(.+)$') {
        $expected = $Matches[1]
        $file = $Matches[2].TrimStart('*')
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash
        if ($actual -ine $expected) {
            throw "SHA-256 mismatch: $file"
        }
        Write-Output "OK $file"
    } else {
        throw "Invalid checksum line: $_"
    }
}
```

项目内的 `configs/resources.lock.json` 与 `experiments/text_resynthesis/reader-sha256.json` 固定了运行资源的校验值。

### 2.2 启动网页

先创建核心环境并准备固定版本的本地推理代码，再安装项目。安装命令使用 `find` 定位 `tools/bootstrap_source.py` 放入 `third_party/` 的 Python 包。

```bash
python3.10 -m venv .venv-core
.venv-core/bin/python -m pip install -r configs/requirements-core.lock.txt
.venv-core/bin/python tools/bootstrap_source.py
```

此时复制下载包中的 `models/` 和 `third_party/`。随后继续安装并校验：

```bash
PKWRAP_CPP_EXT=no .venv-core/bin/python -m pip install --no-build-isolation -e "$(find third_party -type d -name satools -print -quit)" -e .
.venv-core/bin/python manage.py resources --scope product --verify-only
.venv-core/bin/python manage.py serve
```

浏览器打开 `http://127.0.0.1:8000`。`/healthz` 返回服务进程状态；`/readyz` 在匿名化模型加载后返回就绪状态。网页接收 3～20 秒、最大 10 MiB 的 WAV 或 FLAC；麦克风录音需要 `localhost` 或 HTTPS。输出为 WAV。

使用流程：录音或上传 → 选择并预听目标声音 → 提交转换 → 对比原音与匿名结果 → 下载结果。近期记录可以重新打开或删除；后端按会话管理工作区，默认保留 1 小时。

服务就绪后，可使用内置样音检查真实上传、三种声音转换、下载、会话隔离与删除流程：

```bash
.venv-core/bin/python tools/verify_product_v04.py
```

### 2.3 实验评价环境

主实验的词错率评价使用独立的本地语音识别进程。需要运行评价时，在另一个终端启动：

```bash
python3.10 -m venv .venv-asr
.venv-asr/bin/python -m pip install -r configs/requirements-asr.lock.txt
.venv-core/bin/python manage.py resources --scope evaluation --verify-only
.venv-asr/bin/python manage.py asr
```

该进程默认监听 `127.0.0.1:8001`，与 `configs/phase1.yaml` 的 `asr_url` 对应。独立语料上的文字重合成步骤另需运行环境：

```bash
python3.10 -m venv .venv-resynthesis
.venv-resynthesis/bin/python -m pip install -r experiments/text_resynthesis/requirements-reader.txt
```

相应权重已包含在上述百度网盘下载包中。

### 2.4 语料准备

主实验需要 LibriSpeech 的数据归档。下面的命令按固定校验清单取得并核验 `dev-clean`、`test-clean`；后续 `prepare-data` 会将归档解压到 `data/LibriSpeech/`。独立加分实验的 VCTK 样本由第 4 节的 `prepare.py` 和 `parquet_fetch.py` 按固定清单取得。

```bash
.venv-core/bin/python manage.py resources --scope data
```

## 3. 主实验：40 人四条件比较

主实验选取 LibriSpeech `test-clean` 中 40 位说话人的 400 条语音，男女各 20 人。每人 3 条注册、7 条测试，共 120 条注册语音和 280 条测试语音。目标说话人固定为 `6081`。

| 条件 | 设置 |
| --- | --- |
| 原音 | 不做匿名化，作为语音识别和原始声纹验证参照。 |
| 无 VQ | 使用不含向量量化的匿名化条件。 |
| VQ48 | 对内容表征应用 48 码字向量量化。 |
| VQ48 + F0 | 在 VQ48 上加入 15 dB 基频扰动；固定种子为 `2026`、`2027`、`2028`。 |

WER 是词错率，越低表示内容保留越好。EER 是等错误率，在本实验的固定声纹验证协议下越高表示身份越难区分。`OO` 表示原音注册、原音测试；`OA` 表示原音注册、匿名测试；`AA` 表示匿名注册、匿名测试。EER 是试验对上的错误率，并非被识别说话人的比例。

| 条件 | WER ↓ | OA EER ↑ | AA EER ↑ |
| --- | ---: | ---: | ---: |
| 原音 | 1.88% | — | — |
| 无 VQ | 2.37% | 37.89% | 37.56% |
| VQ48 | 4.17% | 48.21% | 48.53% |
| VQ48 + F0（三种子均值） | 4.24% | 49.15% | 48.67% |

原音的 `OO EER` 为 **0.81%**。VQ48 相比无 VQ 提高了本协议下的 OA、AA EER，同时 WER 由 2.37% 增至 4.17%，体现了身份保护与内容保留之间的取舍。两种条件使用各自配套的模型，因此该对比反映完整条件的差异。

基频扰动相对 VQ48 的 OA EER 三种子均值差为 **+0.93 个百分点**，95% 配对区间为 **[-0.31, 2.54]**；AA EER 差为 **+0.13 个百分点**，区间为 **[-1.58, 1.27]**。两个区间均跨零，当前设置下没有观察到稳定增益。基频扰动在已归一化的有声帧上按 15 dB 信噪比加噪，无声帧保持零；各种子先独立评分，再取算术均值。统计采用说话人配对重采样，固定注册集合。

主实验的完整汇总见 `results/main40_estimates.csv` 和 `results/main40_paired_differences.csv`。运行入口：

项目随附 [主实验案例页](src/speaker_anon/web/casebook/index.html)：从固定实验中选取四条语音，展示原音、无 VQ、VQ48 和基频扰动条件的音频、逐条词错率、识别文本及音高曲线。启动网页后也可从导航进入 `/static/casebook/index.html`。案例用于解释单条语音的变化，总体结论以 40 人统计结果为准。

```bash
.venv-core/bin/python manage.py experiment                 # 查看清单
.venv-core/bin/python manage.py experiment main40 status   # 查看状态
.venv-core/bin/python manage.py experiment main40 verify   # 核验本地实验记录
.venv-core/bin/python manage.py experiment main40 prepare  # 准备 40 人协议
.venv-core/bin/python manage.py experiment main40 run      # 批量推理
```

`prepare` 与 `run` 使用 `data/LibriSpeech/` 中的语料，接续固定的 20 人基线记录 `outputs/benchmarks/test_mini/` 和 `outputs/benchmarks/f0_snr15_20261029/`。`verify` 读取 `outputs/benchmarks/main40_20261029/` 中保存的逐条结果和来源记录。仓库提供汇总表；运行过程在 `outputs/` 生成原始音频、试验分数与中间证据。

首次构建完整主实验时，在启动语音识别评价进程后，按以下顺序建立 20 人基线、三种子基频条件，再运行上面的 `main40 prepare` 和 `main40 run`。语料应位于 `data/LibriSpeech/`。

```bash
.venv-core/bin/python -m speaker_anon.cli prepare-data --split test-clean --speakers-per-sex 10
.venv-core/bin/python -m speaker_anon.cli evaluate --manifest data/manifests/test_mini.csv --run-dir outputs/benchmarks/test_mini
.venv-core/bin/python experiments/main/run_f0_experiment.py
.venv-core/bin/python manage.py experiment main40 prepare
.venv-core/bin/python manage.py experiment main40 run
.venv-core/bin/python manage.py experiment main40 verify
```

## 4. 加分实验：聚合风险与改进分析

### 4.1 多条匿名语音聚合

主实验按单条测试语音评价。加分实验固定注册端，将同一说话人的 **1、3、5 条**匿名测试语音聚合后重新评分，考察多次发布语音时身份线索的变化。该实验沿用主实验 40 人样本及固定声纹验证器，并增加等时长控制与诊断分析。

VQ48 的 OA EER 从单条的 **48.21%** 变为五条聚合的 **48.09%**，基本持平；AA EER 从 **48.53%** 降至 **41.67%**。在这组数据中，匿名注册端与多条匿名测试语音的匹配更容易暴露身份，而原音注册端没有出现同等幅度的变化。这个差异促使项目继续检验独立语料和方法改动。

```bash
.venv-core/bin/python manage.py experiment multiutterance main
.venv-core/bin/python manage.py experiment multiutterance duration
.venv-core/bin/python manage.py experiment multiutterance verify
```

### 4.2 独立语料上的组合方案

针对多条匿名语音中可能保留的说话习惯和韵律线索，项目设计文字重合成、音高模板与停顿压缩的组合路径。先将输入语音转写并重新朗读，以削弱原始声学线索；随后执行 VQ48 转换，在转换时注入音高模板，并对输出语音压缩停顿。具体处理顺序由 `experiments/independent_combo/bench.py` 固定。

在独立 VCTK 语料上，固定选取 **32 位说话人、256 条语音**，比较 VQ48 与组合方案。五条匿名语音聚合的 AA EER 点估计从 **37.50%** 提升至 **47.50%**，WER 从 **7.63%** 降至 **6.02%**。AA5 EER 配对差值的 95% 区间为 **[-2.14, 15.83] 个百分点**：点估计显示改善，区间尚不足以支持稳定提升的结论。

### 4.3 消融：确认有效步骤

最后在同一独立语料及评分协议上增加“仅文字重合成 + VQ48”条件，与 VQ48 基线和完整组合方案配对比较。结果显示，**文字重合成解释了大部分 WER 下降**；音高模板与停顿压缩没有提供稳定的额外收益。因此，文字重合成是这组改动中对内容质量改善证据最明确的步骤。

独立语料实验依次固定候选样本、取得语音、确定最终清单、生成匿名语音、获取识别结果、评分并核验。语音识别评价进程和文字重合成环境应已启动或安装。

```bash
.venv-core/bin/python -m pip install -r experiments/independent_combo/requirements-data.txt
.venv-core/bin/python experiments/independent_combo/prepare.py --candidates-only
.venv-core/bin/python experiments/independent_combo/parquet_fetch.py
.venv-core/bin/python experiments/independent_combo/prepare.py
.venv-core/bin/python experiments/independent_combo/bench.py
.venv-core/bin/python experiments/independent_combo/asr.py
.venv-core/bin/python experiments/independent_combo/score.py
.venv-core/bin/python experiments/independent_combo/audit.py
.venv-core/bin/python manage.py experiment independent-combo verify
```

消融实验沿用上一步保存的样本清单、生成音频和配对抽样记录。先冻结消融协议与代码哈希，再依次生成音频、识别、评分、审计和固定案例：

```bash
.venv-core/bin/python manage.py experiment final-bonus-supplement prepare
.venv-core/bin/python experiments/final_bonus_supplement/bench.py
.venv-core/bin/python experiments/final_bonus_supplement/asr.py
.venv-core/bin/python experiments/final_bonus_supplement/score.py
.venv-core/bin/python experiments/final_bonus_supplement/audit.py
.venv-core/bin/python experiments/final_bonus_supplement/cases.py
.venv-core/bin/python manage.py experiment final-bonus-supplement verify
```

## 5. 文件与目录说明

以下按职责列出代码、配置与交付文件。`models/`、`third_party/`、`outputs/` 和语料目录是安装或运行时的本地资源，不随 Git 仓库提交。

### 根目录、配置与结果

| 文件 | 作用 |
| --- | --- |
| `manage.py` | 网页、资源校验、语音识别进程、测试和实验阶段的统一入口。 |
| `pyproject.toml` | Python 包声明、版本要求与测试配置。 |
| `.gitignore` | 排除权重、语料、运行证据、环境和缓存。 |
| `THIRD_PARTY_NOTICES.txt` | 随附素材、字体、样音与依赖的权利说明。 |
| `configs/phase1.yaml` | 推理设备、目标说话人、音频格式、路径及服务参数。 |
| `configs/resources.lock.json` | 推理与评价资源的路径、大小和 SHA-256 清单。 |
| `configs/requirements-core.lock.txt` | 核心推理与网页环境依赖。 |
| `configs/requirements-asr.lock.txt` | 独立语音识别评价环境依赖。 |
| `configs/main40_experiment.json` | 40 人主实验的样本、条件和统计协议。 |
| `configs/f0_experiment.json` | 基频扰动条件的计算与评价设置。 |
| `configs/bonus_multiutterance_v1.json` | 多条语音聚合实验的样本、攻击条件和统计设置。 |
| `data/manifests/test_main40.csv` | 主实验语音及注册、测试划分清单。 |
| `results/main40_estimates.csv` | 主实验各条件指标与区间。 |
| `results/main40_paired_differences.csv` | 主实验条件间配对差值与区间。 |
| `experiments/catalog.json` | 统一入口可调用的实验及阶段。 |

### 核心包 `src/speaker_anon/`

| 文件 | 作用 |
| --- | --- |
| `__init__.py` | Python 包入口。 |
| `api.py` | 网页路由、静态文件、服务启动和健康检查。 |
| `product_api.py` | 上传、工作区、转换任务、结果文件和接口错误处理。 |
| `workspaces.py` | 会话、任务队列、持久化、恢复及过期清理。 |
| `studio.py` | 网页声音预设与目标声音切换。 |
| `voice_style.py` | 网页预设声音的音高风格处理。 |
| `anonymizer.py` | 模型加载、内容与基频提取、匿名语音生成。 |
| `audio.py` | 音频检查、预处理、补齐和 WAV 保存。 |
| `config.py` | 配置读取、文件哈希和结果写入。 |
| `pipeline.py` | 单条语音推理、评价、缓存及来源记录。 |
| `cli.py` | 数据准备、单条推理和批量评价的底层命令。 |
| `dataset.py` | 语料清单构建与校验。 |
| `benchmark.py` | 固定样本批量运行、试验对生成及汇总。 |
| `asr_client.py` | 与本地语音识别评价进程通信。 |
| `asv.py` | 声纹表征提取与相似度计算。 |
| `metrics.py` | WER、EER 等基础指标。 |
| `f0_noise.py` | 固定信噪比的基频扰动。 |
| `main_statistics.py` | 主实验的配对统计与区间。 |
| `bonus_statistics.py` | 多条语音聚合实验的评分统计。 |
| `enrollment_statistics.py` | 独立语料注册端与测试端的配对重采样。 |
| `uncertainty.py` | 重采样与不确定性计算。 |
| `evidence.py` | 样本覆盖、结果结构和实验完整性核验。 |
| `doctor.py` | 运行环境和资源检查。 |
| `resources.py` | 固定资源的获取与校验逻辑。 |

### 网页 `src/speaker_anon/web/`

| 文件或目录 | 作用 |
| --- | --- |
| `index.html` | 首页、转换页和方法介绍页的结构。 |
| `product.css` | 页面布局、组件与响应式样式。 |
| `product.js` | 页面状态、接口请求、任务和近期记录交互。 |
| `recorder.js` | 麦克风录音与 WAV 文件编码。 |
| `pcm-capture.js` | 浏览器录音的 PCM 采集处理器。 |
| `player.js` | 原音与匿名音频的对比播放器。 |
| `assets/` | 字体、图标、人物插图及许可文本。 |
| `audio/presets.json` | 三种目标声音的界面预设。 |
| `audio/*.wav`、`audio/*.txt` | 预听和示例音频及说明。 |
| `casebook/index.html`、`casebook/manifest.json`、`casebook/audio/` | 固定案例的离线试听页面、清单和音频。 |

### 主实验与加分实验 `experiments/`

| 文件 | 作用 |
| --- | --- |
| `main/run_main40.py` | 固定 40 人样本并执行主实验。 |
| `main/monitor_main40.py` | 读取主实验进度。 |
| `main/analyze_main40.py` | 核验逐条结果并生成主实验统计。 |
| `main/run_f0_experiment.py` | 执行三种子基频扰动。 |
| `main/analyze_f0_experiment.py` | 汇总基频扰动结果。 |
| `bonus/run_bonus_multiutterance.py` | 多条语音聚合与等时长控制。 |
| `bonus/analyze_bonus_diagnostics.py` | 聚合风险的诊断分析。 |
| `bonus/verify_bonus_independent.py` | 独立重算聚合分数与区间。 |
| `independent_combo/prepare.py` | 固定独立语料样本。 |
| `independent_combo/parquet_fetch.py` | 按固定样本提取语音。 |
| `independent_combo/bench.py` | 生成 VQ48 与组合方案语音。 |
| `independent_combo/asr.py` | 评价组合实验的识别结果。 |
| `independent_combo/score.py` | 计算 WER、EER 与配对差值。 |
| `independent_combo/audit.py` | 核对样本、音频、转录与处理记录。 |
| `independent_combo/verify.py` | 从已保存分数重算指标。 |
| `independent_combo/accumulation_followup.py` | 单条到五条语音的补充诊断。 |
| `independent_combo/requirements-data.txt` | 独立语料获取步骤的依赖。 |
| `final_bonus_supplement/bench.py` | 生成仅文字重合成的消融音频。 |
| `final_bonus_supplement/prepare.py` | 冻结消融协议、来源哈希和固定案例。 |
| `final_bonus_supplement/asr.py` | 评价消融音频的识别结果。 |
| `final_bonus_supplement/score.py` | 在相同配对抽样下计算消融结果。 |
| `final_bonus_supplement/audit.py` | 核对消融运行的来源和覆盖情况。 |
| `final_bonus_supplement/verify.py` | 复核消融指标与固定案例。 |
| `final_bonus_supplement/cases.py` | 生成固定案例的离线试听材料。 |
| `text_resynthesis/convert.py` | 单条语音的文字重合成与匿名化入口。 |
| `text_resynthesis/synth.py` | 本地识别、文字朗读与音频输出。 |
| `text_resynthesis/batch_reader.py` | 批量实验的独立朗读进程。 |
| `text_resynthesis/fetch.py` | 文字重合成资源的校验与准备。 |
| `text_resynthesis/reader-sha256.json` | 文字重合成资源的 SHA-256 清单。 |
| `text_resynthesis/requirements-reader.txt` | 文字重合成环境依赖。 |
| `pitch_template/run.py` | 组合方案中的音高模板。 |
| `temporal_mitigations/run.py` | 组合方案中的停顿压缩。 |

### 服务、工具与检查

| 文件或目录 | 作用 |
| --- | --- |
| `services/asr_worker.py` | 独立的本地语音识别评价服务。 |
| `deploy/huawei/nginx.conf` | 已部署实例的 HTTPS 反向代理与请求大小配置。 |
| `deploy/huawei/papervoice.service` | 已部署实例的后台服务、运行目录与重启策略。 |
| `tools/bootstrap_source.py` | 准备并校验固定版本的本地推理代码。 |
| `tools/prepare_resources.py` | 根据资源清单检查权重完整性。 |
| `tools/verify_product_v04.py` | 使用内置音频检查网页转换流程。 |
| `tests/test_*.py` | 后端接口、音频、统计、工作区和证据核验测试。 |
| `tests/browser/test_*.cjs`、`tests/browser/check_home_polish.cjs` | 浏览器录音、播放器和页面状态检查。 |
| `tests/browser/package.json`、`package-lock.json` | 浏览器测试的依赖及锁定版本。 |

运行核心测试：

```bash
.venv-core/bin/python manage.py test
```

## 6. 如何阅读项目结果

主实验回答论文方法在固定 40 人协议下的内容保留与身份保护表现；加分实验回答多次发布匿名语音后的聚合风险，以及改动步骤是否带来可重复的改善。比较结果时，应同时核对注册/测试条件、聚合条数、WER、EER 和配对区间。

仓库保存代码、固定协议、主实验汇总表与网页示例。权重通过上述百度网盘链接提供；语料和运行时逐条证据保存在对应本地目录。运行相应实验阶段可生成匿名音频、逐条评分和统计记录。

## 7. 华为云部署

PaperVoice 已部署在 [公开 HTTPS 入口](https://120.46.95.105/)。`deploy/huawei/nginx.conf` 将 HTTPS 请求转发到本机的 FastAPI 服务；`deploy/huawei/papervoice.service` 固定服务账户、运行目录、单进程启动和重启策略。2026 年 11 月 26 日检查时，线上首页与 `/readyz` 均返回 200，模型处于就绪状态。线上部署与仓库代码应使用同一版本；当前案例页随仓库提供，尚未同步到该线上实例。

## 8. 安装与运行验证

2026 年 11 月 25 日在 macOS、Python 3.10 的干净检出中，按本页命令重新安装了核心、语音识别和文字重合成环境。22 个网盘文件全部通过 SHA-256 校验；网页模型进入就绪状态，内置样音的三种声音转换及会话、下载、删除流程通过 45 项实际接口检查；单条推理完成语音识别和声纹评价，文字重合成生成了可读取的 WAV；36 项自动测试通过。20 人基线清单和 40 人准备阶段的清单哈希与已完成实验一致，独立语料的 512 条候选清单哈希也一致。

全量 40 人推理、256 条独立语料推理与最终消融没有在这次干净检出中重新执行。Linux 运行命令与 macOS 共用 POSIX 路径，但尚无独立机器的完整运行记录；原生 Windows 当前仅提供权重校验命令。
