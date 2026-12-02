# PaperVoice

**语音匿名化系统的复现、评测与应用。**

PaperVoice将录音转换为指定声音，在保留说话内容的同时减少身份线索。项目基于Interspeech2022论文[Are disentangled representations all you need to build speaker anonymization systems?](https://www.isca-archive.org/interspeech_2022/pierre22_interspeech.html)，完成匿名化推理、40人四组对照实验、网页开发和华为云部署，并进一步研究多段匿名语音的身份关联风险与改进方法。

**模型权重：[百度网盘下载](https://pan.baidu.com/s/1BQFzr-3dLAXJgb_mTaGBfQ)，提取码`3t8k`。文件放置与校验步骤见[模型资源](#模型资源)。**

[系统架构](#系统架构) · [项目目录](#项目目录) · [产品运行](#产品运行) · [模型资源](#模型资源) · [实验运行](#实验运行) · [实验结果](#实验结果) · [华为云部署](#华为云部署)

## 系统架构

系统由网页服务、共用推理和实验评测三部分组成。网页通过FastAPI提交转换任务，实验脚本按固定清单批量调用模型，两者共用`core/`中的音频处理和匿名化程序。

```mermaid
flowchart TD
    W["web/：录音、上传、选音色"] --> B["backend/：接口、队列、会话"]
    B --> C["core/：共用匿名化推理"]
    E["experiments/：批量实验"] --> C
    M["models/、vendor/：权重和模型实现"] --> C
    C --> A["outputs/：匿名音频"]
    A --> P["网页：试听、对比、下载"]
    A --> V["实验：ASR和ASV评价"]
    V --> R["实验报告、统计表和案例"]
    classDef neutral fill:#F2F2F2,stroke:#777777,color:#222222,stroke-width:1px
    classDef focus fill:#DADADA,stroke:#666666,color:#222222,stroke-width:1.5px
    class W,B,E,M,A,P,V,R neutral
    class C focus
    linkStyle default stroke:#777777,stroke-width:1.5px
```

**推理流程。** 输入统一为16kHz单声道。wav2vec2与TDNN-F提取内容特征，VQ48用48个码字约束内容表示；YAAPT提取F0音高，HiFi-GAN根据内容、处理后的F0和目标身份生成语音。各模块按时间对齐，生成后裁去输入补齐部分，保存完整WAV。

**产品流程。** 网页默认使用VQ48，提供三种目标音色。后端在启动时加载模型，由单个CPU worker依次处理任务，并返回排队、运行、完成或失败状态。源录音和生成结果按会话保存在产品工作区。

**实验流程。** 脚本固定输入、模型、目标身份和随机种子，生成各组音频后，分别用ASR计算词错误率WER、用ASV计算身份验证等错误率EER。音频、转写和声纹分数保留为运行产物，统计程序据此计算差值、置信区间并复核结果。

## 项目目录

下表中的文件名相对于所在目录。

### 基础代码

| 目录或文件 | 职责 |
| --- | --- |
| `web/` | 前端页面、录音、音色选择、播放器和静态资源，由后端直接提供页面。 |
| `backend/` | FastAPI接口、转换任务队列、会话与文件管理；服务入口为`backend.api:app`。 |
| `core/` | 共用推理、音频处理和评价函数。`cli.py`组织数据准备与评价命令；`dataset.py`准备样本清单；`benchmark.py`执行基线转换、转写和声纹评价。 |
| `configs/` | 参数与资源配置。`requirements-core.lock.txt`固定产品环境依赖；`resources.lock.json`记录资源地址、版本和校验值。 |
| `data/` | 语料与样本清单。`manifests/vctk_candidates.json`固定VCTK候选录音；`VCTK/original/`保存原始录音，`VCTK/composite/`保存拼接后的实验输入。 |
| `models/` | 模型权重。`vq48/`用于产品和实验，`no_vq/`用于对照，`asv/final.jit`用于声纹验证。 |
| `vendor/` | 推理依赖代码与模型结构。`satools/`是推理Python库，`architectures/`保存项目使用的模型结构定义。 |
| `deploy/` | `papervoice.service`配置systemd后台服务；`nginx.conf`配置HTTPS访问和后端转发。 |
| `tests/` | 后端、统计与前端测试。`browser/test_product_state.cjs`测试前端状态；`browser/test_product_player.cjs`测试播放器逻辑。 |
| `tools/` | 安装与资源准备脚本。`bootstrap_source.py`补齐推理依赖代码；`setup.sh product`安装产品环境，`setup.sh`安装完整实验环境；`prepare_resources.py`准备资源，`reproduce.py`串联实验，`verify_product.py`验证产品接口。 |
| `manage.py` | 统一命令入口，组织资源准备、网页服务、ASR评价服务、实验执行和测试。 |

### 实验代码

`experiments/`按`main/`与`bonus/`组织实验。`asr_worker.py`提供SpeechBrain评价服务，`catalog.json`记录实验阶段与执行命令。

**主实验`main/`**

- `run_f0_experiment.py`生成并评价首批20人的三种子F0结果；`run_main40.py`准备新增20人并合并40人结果。
- `analyze_main40.py`汇总指标、方法差值和逐句变化，并复核保存的结果；`statistics.py`计算配对重采样区间。
- `analyze_f0_experiment.py`分析前期F0实验的种子波动和逐句变化；`monitor_main40.py`读取记录并显示运行进度。

**风险分析与方法开发`bonus/`**

- `risk.py`读取主实验声纹，计算多条聚合的EER、Top1命中率及等时长对照；`causes.py`分析注册条件和章节关系。
- `pitch.py`开发音高模板并与原VQ48比较；`pauses.py`复用开发音频，测试停顿压缩和语速调整。
- `statistics.py`实现聚合评分与配对重采样；`enrollment_statistics.py`处理注册端和测试端共享身份时的抽样权重。
- `verify_risk.py`从保存的分数重算风险指标，核对汇总表和重采样结果。

**独立验证与消融**

`bonus/validation/`在VCTK固定样本上比较原VQ48与完整方案；`bonus/ablation/`复用同批清单和结果，增加文字重合成＋VQ48条件。两个目录采用相同的阶段文件分工。

| 文件 | 职责 |
| --- | --- |
| `prepare.py` | 准备或读取固定样本清单，设置比较条件。 |
| `generate.py` | 生成相应方案的音频与声纹。 |
| `transcribe.py` | 调用SpeechBrain，取得生成语音的评价转写。 |
| `evaluate.py` | 计算WER、单条与聚合EER、方法差值和区间。 |
| `check.py` | 核对样本分组、文件数量、转写和方法记录。 |
| `verify.py` | 从保存的试验分数重算指标；消融还检查案例音频链接。 |

`validation/accumulation_followup.py`分析单条到五条聚合的变化；`validation/download.py`按固定名单补充下载录音，数据读取依赖列于`validation/requirements-data.txt`。`ablation/cases.py`生成原音与三种方案的音频、文本对照页面。

**文字重合成`bonus/resynthesis/`**

- `synth.py`加载Whisper和Piper，完成转写与固定声音朗读；`batch_reader.py`复用已加载模型处理批量任务。
- `convert.py`串联单文件重合成与VQ48转换；`fetch.py`下载并校验重合成模型。
- `reader-sha256.json`记录模型校验值；`requirements-reader.txt`固定独立环境依赖。

### 结果文件

| 目录 | 保存内容 |
| --- | --- |
| `outputs/studio_v04/` | 产品工作区，保存用户上传的录音和各次转换结果。 |
| `outputs/benchmarks/` | 按实验保存输入清单、生成音频、转写、声纹、分数和统计记录。 |
| `experiments/results/main/` | 主实验报告、指标、配对差值、实验配置与样本清单，文件直接放在该目录。 |
| `experiments/results/bonus/` | 加分实验报告及风险、原因、方法开发、独立验证和消融的统计结果，文件直接放在该目录。 |
| `experiments/cases/main/` | `主实验案例分析.docx`解释典型录音；`index.html`提供音频和文本对照，`audio/`、`figures/`保存音频与图表；本地服务启动后访问[主实验案例](http://127.0.0.1:8000/cases/main/index.html)。 |
| `experiments/cases/bonus/` | `加分实验案例分析.docx`解释改进案例；`index.html`及配套音频、图表展示各方法的输出；本地服务启动后访问[加分实验案例](http://127.0.0.1:8000/cases/bonus/index.html)。 |
| `experiments/cases/bonus/generated/` | 消融案例阶段生成的`cases.html`和逐条数据`cases.json`，生成后在本地浏览器打开`cases.html`。 |

**主实验结果文件：`experiments/results/main/`**

| 文件 | 内容 |
| --- | --- |
| [主实验结果.docx](experiments/results/main/主实验结果.docx) | 主实验完整结果分析 |
| `main40_estimates.csv` | 各条件的WER、EER及95%置信区间 |
| `main40_paired_differences.csv` | 条件间的配对差值及95%置信区间 |
| `main40_experiment.json`、`f0_experiment.json` | 40人主实验与F0扰动实验的固定设置 |
| `phase1.yaml`、`test_main40.csv` | 运行参数快照与400条语音的注册、测试清单 |

**加分实验结果文件：`experiments/results/bonus/`**

| 文件 | 内容 |
| --- | --- |
| [加分实验结果.docx](experiments/results/bonus/加分实验结果.docx) | 加分实验完整结果分析 |
| `risk_metrics.csv`、`risk_differences.csv` | 1、3、5条录音聚合的EER、Top1及配对差值 |
| `duration_metrics.csv`、`duration_differences.csv` | 固定总时长后的完整对照，包含OA、AA及共同方向校正条件 |
| `chapter_metrics.csv`、`chapter_differences.csv` | 注册与测试章节分离或允许重叠的分组结果 |
| `speaker_similarity.csv` | 同人与异人的声纹相似度、差距及注册声纹均值范数 |
| `development_results.json` | 音高模板的预试验与24人结果、停顿与语速结果，以及方案间配对差值 |
| `validation_results.json` | VCTK独立验证的指标、区间和判定；`accumulation_analysis`保存单条到五条聚合的补充分析 |
| `ablation_results.json` | 原VQ48、文字重合成＋VQ48、完整组合方案的三条件消融结果 |

上述文件整理自已完成的实验记录。等时长结果采用覆盖原表的扩展表；开发实验按`pitch_pilot`、`pitch_holdout`、`pause_and_tempo`、`method_differences`合并，保留各项原始数值。风险、时长、章节CSV中的错误率、命中率及差值使用比例单位，乘100后分别为百分比和百分点；主实验CSV通过`unit`列注明单位。开发、独立验证与消融JSON中的错误率使用百分数，差值使用百分点；开发结果中的三元素差值数组依次为估计值、区间下界、区间上界。

重跑产生的音频、转写、声纹与统计记录写入`outputs/benchmarks/`，主实验另生成`experiments/results/main/generated_report.txt`。

## 产品运行

**在线产品：[打开PaperVoice](https://120.46.95.105/)。**

### 运行环境

项目使用Python3.10、PyTorch2.1.2，默认在CPU上推理，正式实验使用英语语音。网页演示建议4核CPU、8GiB内存；完整实验建议16GiB及以上内存，并在模型、语料之外预留至少12GiB结果空间。

以下示例假设项目位于`~/PaperVoice`；实际目录不同，请替换`cd`路径。后续命令均在含有`manage.py`的项目根目录执行：

```bash
cd "$HOME/PaperVoice"
```

#### Linux（Ubuntu22.04，x86_64）

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev build-essential ffmpeg libsndfile1 curl
```

#### macOS

使用[Homebrew](https://brew.sh/)安装依赖：

```bash
brew install python@3.10 ffmpeg libsndfile
export PATH="$(brew --prefix python@3.10)/bin:$PATH"
```

#### Windows

使用WSL2的Ubuntu22.04运行后端与实验，网页通过Windows浏览器访问。首次安装WSL2，在管理员PowerShell执行：

```powershell
wsl --install -d Ubuntu-22.04
```

按提示完成安装后，打开Ubuntu终端并将项目放入其用户目录；Python安装与运行命令均在Ubuntu终端执行。

### 环境安装

产品和实验先安装共用的`.venv-core`。安装脚本根据操作系统选择PyTorch包、准备推理代码并安装项目：

```bash
bash tools/setup.sh product
```

### 模型资源

从[百度网盘下载权重包](https://pan.baidu.com/s/1BQFzr-3dLAXJgb_mTaGBfQ)，提取码`3t8k`。解压后，在项目根目录打开终端，把第一行改成解压目录的实际路径，再执行：

```bash
WEIGHTS_DIR="/解压目录的实际路径"
mkdir -p models/no_vq models/vq48 models/asv
cp -R "$WEIGHTS_DIR/models/." models/
cp "$WEIGHTS_DIR/third_party/SA-toolkit/egs/asr/librispeech/exp/chain/bn_tdnnf_wav2vec2_100h_aug/conf.pt" models/no_vq/conf.pt
cp "$WEIGHTS_DIR/third_party/SA-toolkit/egs/asr/librispeech/exp/chain/bn_tdnnf_wav2vec2_vq_48/conf.pt" models/vq48/conf.pt
cp "$WEIGHTS_DIR/models/asv/resnet_v1/final.jit" models/asv/final.jit
```

网盘文件放好后，运行命令确认模型齐全。只使用网页，运行第一条；重跑完整实验，运行第二、三条：

```bash
.venv-core/bin/python manage.py resources --scope product --verify-only
.venv-core/bin/python manage.py resources --scope evaluation --verify-only
.venv-core/bin/python experiments/bonus/resynthesis/fetch.py
```

前两条会核对文件大小和校验值，显示`verified`表示通过；缺文件时会指出路径。第三条用于准备加分实验的语音转写与重合成模型：已有文件会复用，缺失文件会自动下载。

如果无法使用网盘，可以改用命令下载。只使用网页，运行第一条；重跑完整实验，运行第二、三条：

```bash
.venv-core/bin/python manage.py resources --scope product
.venv-core/bin/python manage.py resources --scope evaluation
.venv-core/bin/python experiments/bonus/resynthesis/fetch.py
```

LibriSpeech和VCTK语料在“实验运行”一节准备。

### 服务启动

```bash
.venv-core/bin/python manage.py serve
```

在本机启动服务后，打开[http://127.0.0.1:8000](http://127.0.0.1:8000)，等待模型加载后即可使用。前端页面与接口由同一服务提供。

1. 录音或上传WAV、FLAC，时长3～20秒，文件不超过10MiB。
2. 试听并选择预设声音；试听按钮播放样音，选择按钮确定转换目标。
3. 提交转换，完成后对比原音与匿名音、下载WAV；同一输入可生成多个结果（Take）。

浏览器录音需允许麦克风权限，并通过本机回环地址或HTTPS访问。服务在当前终端持续运行，按`Ctrl+C`停止。

上传文件及结果自上传起保留1小时，刷新、下载和新增Take沿用原有效期。用户可主动删除，过期或删除后链接失效。浏览器Cookie用于恢复有效会话。语音中的姓名等直接身份信息仍随说话内容保留。

## 实验运行

### 环境准备

完成前面的共用环境安装后，准备评价模型、LibriSpeech语料、重合成模型和实验依赖：

```bash
.venv-core/bin/python manage.py resources --scope evaluation
.venv-core/bin/python manage.py resources --scope data
.venv-core/bin/python experiments/bonus/resynthesis/fetch.py
bash tools/setup.sh
```

统一安装脚本配置三套环境：

| 环境 | 职责 |
| --- | --- |
| `.venv-core` | 匿名化推理、实验执行和统计分析 |
| `.venv-asr` | SpeechBrain识别最终输出，计算WER |
| `.venv-resynthesis` | Whisper自动转写、Piper固定声音朗读 |

Whisper转写用于改进方法中的语音生成，SpeechBrain转写用于评价生成结果。实验直接调用推理代码，无需先启动网页。

在终端1启动评价ASR，实验期间保持运行：

```bash
.venv-asr/bin/python manage.py asr
```

终端2同样进入项目根目录，确认评价服务返回`"ready":true`后执行下文实验：

```bash
curl http://127.0.0.1:8001/readyz
```

### 主实验

使用LibriSpeech `test-clean`中的40位说话人，男女各20人，每人3条注册、7条测试，共400条录音，其中280条用于测试。四组使用相同输入和固定评价器，三组匿名化条件统一使用目标身份`6081`。

| 条件 | 处理设置 |
| --- | --- |
| 原音 | 保留原录音，作为识别与验证参照 |
| 无VQ | 使用发布的连续内容表示模型及配套生成器 |
| VQ48 | 使用发布的VQ48模型及配套生成器 |
| VQ48＋F0扰动 | 沿用逐句F0归一化，在有声帧加入目标信噪比15dB的高斯噪声，无声帧保持0 |

F0扰动采用2026、2027、2028三个种子，分别处理同一批录音并评价，再计算指标均值。无VQ与VQ48的比较对应两套配套模型的整体表现。

```bash
.venv-core/bin/python manage.py reproduce main --run
```

该入口依次完成首批20人基线、F0实验、新增20人转换及完整40人统计。各组共用固定的注册与测试清单。音频、转写和分数写入`outputs/benchmarks/`对应目录；40人总体指标及配对差值保存在`outputs/benchmarks/main40_20261029/statistics.json`，文字报告写入`experiments/results/main/generated_report.txt`。`experiments/results/main/`中的两份CSV是随项目提供的既有汇总表。

### 加分实验

加分实验从多段匿名录音的身份关联风险出发，依次分析影响因素、筛选改进，并在新说话人上验证。

| 阶段 | 实验内容 |
| --- | --- |
| 风险验证 | 固定原40人的3条注册语音，聚合1、3、5条匿名测试语音，比较OA和AA结果 |
| 原因分析 | 控制注册条件、语音时长、片段来源和聚合方式，分析身份匹配变化 |
| 方法开发 | 比较音高模板、停顿压缩、语速调整及文字重合成，结合WER筛选方案 |
| 独立验证 | 在VCTK的32位新说话人上比较原VQ48与完整组合 |
| 同批消融 | 增加文字重合成＋VQ48，分析音高和停顿处理合用时的附加效果 |

完整组合为：**原音→Whisper转写→Piper固定声音朗读→带固定音高轮廓的VQ48→停顿压缩**。生成使用实际自动转写，参考文本用于WER评价。

主实验完成后，按批处理依赖依次运行：

```bash
.venv-core/bin/python manage.py reproduce development --run
.venv-core/bin/python manage.py reproduce bonus --run
```

`development`执行音高、停顿和语速开发；`bonus`执行风险分析、原因对照、VCTK验证与消融。前期候选筛选及其他研究记录保存在加分实验报告中。

VCTK准备阶段根据`data/manifests/vctk_candidates.json`读取本地录音并补齐缺失样本，下载文件存入`data/VCTK/original/`，拼接文件存入`data/VCTK/composite/`。512个原片段按固定规则两两连接，中间插入200ms静音，组成256条输入；每人3条注册、5条测试，注册与测试不共享原片段。数据读取依赖列在`experiments/bonus/validation/requirements-data.txt`。

```text
data/VCTK/
├── original/     # 512条原始录音
└── composite/    # 256条拼接输入
```

运行产物写入`outputs/benchmarks/`对应实验目录。消融的`cases`阶段生成`experiments/cases/bonus/generated/cases.html`和`cases.json`。

### 分阶段执行

首次复现按前面的完整流程运行。需要单独运行某一步时，使用`manage.py experiment 实验入口 阶段名`，并先完成该步骤之前的阶段。

例如，独立验证的音频生成完成后，执行语音识别评价：

```bash
.venv-core/bin/python manage.py experiment validation transcribe
```

| 实验入口 | 阶段顺序 | 开始前需要 |
| --- | --- | --- |
| 主实验 `main40` | `prepare → run → analyze → verify` | 首批20人基线和三种子F0结果 |
| 聚合风险 `risk` | `freeze → main → duration → diagnostics → validate → verify` | 完整主实验结果 |
| 独立验证 `validation` | `prepare → generate → transcribe → evaluate → check → verify → followup` | 实验环境和文字重合成模型；VCTK由`prepare`准备 |
| 消融实验 `ablation` | `prepare → generate → transcribe → evaluate → check → cases → verify` | 独立验证的样本清单与结果 |

## 实验结果

### 评价协议

WER统计识别文本中的错词、漏词和多余词，占全部参考词数的比例，数值越低，识别错误越少。EER衡量声纹验证中两类错误相等时的错误率；在当前固定验证器下，接近50%表示同人与异人更难区分。

| 协议 | 注册端 | 测试端 |
| --- | --- | --- |
| OO | 原音 | 原音 |
| OA | 原音 | 匿名音 |
| AA | 对应方法的匿名音 | 对应方法的匿名音 |

注册语音先聚合为说话人模板，再与测试语音匹配。候选限定为同性别，男女EER分别计算后取平均；置信区间按说话人成组配对重采样，保留同一人多条录音之间的联系。

### 主实验结果

| 条件 | WER↓ | OA EER | AA EER |
| --- | ---: | ---: | ---: |
| 原音 | 1.88% | — | — |
| 无VQ | 2.37% | 37.89% | 37.56% |
| VQ48 | 4.17% | 48.21% | 48.53% |
| VQ48＋F0扰动，三种子均值 | 4.24% | 49.15% | 48.67% |

原音OO EER为0.81%。VQ48相较无VQ使AA EER提高10.98个百分点、WER增加1.80个百分点：身份匹配更困难，同时付出一定的内容识别代价。F0扰动的AA增量为0.13个百分点，95%配对区间为[−1.58,1.27]，整体变化较小。

差值由未舍入指标计算，可能与表内显示值直接相减相差0.01个百分点。完整统计见[指标表](experiments/results/main/main40_estimates.csv)和[配对差值表](experiments/results/main/main40_paired_differences.csv)。

### 多段关联风险

以下为VQ48在40人样本上的结果。

| 条件 | 1条测试语音 | 3条测试语音 | 5条测试语音 |
| --- | ---: | ---: | ---: |
| OA EER | 48.21% | 48.41% | 48.09% |
| AA EER | 48.53% | 45.09% | 41.67% |

本轮沿用原40人与固定分数方向。AA从单条到五条下降6.87个百分点，95%配对区间为[0.50,11.55]；OA基本保持在48%左右。攻击者拥有匹配的匿名参考时，合用多段录音能提高身份区分能力。

### 独立验证结果

VCTK验证使用32位新说话人，男女各16人。**AA5表示聚合5条匿名测试语音，注册端仍使用3条匿名参考。**

| 方法 | AA5声纹聚合EER | WER↓ |
| --- | ---: | ---: |
| 原VQ48 | 37.50% | 7.63% |
| 文字重合成＋VQ48 | 43.75% | 5.47% |
| 文字重合成＋VQ48＋固定音高轮廓＋停顿压缩 | 47.50% | 6.02% |

本轮允许攻击者反转分数方向，男女分别取`min(EER,100%−EER)`后平均。完整组合的AA5提高10.00个百分点，95%差值区间为[−2.14,15.83]；WER下降1.61个百分点，区间为[−2.91,−0.31]。内容识别有所改善，隐私收益在不同抽样下仍有较大波动。另两项攻击采用逐条分数平均和共同声纹成分校正，EER分别提高1.46和2.29个百分点。

文字重合成＋VQ48取得了三种方案中的最低WER。再加入音高和停顿处理，AA5点估计提高3.75个百分点，区间为[−5.80,8.95]，WER回升至6.02%。消融表明，内容收益主要来自文字重合成，附加处理的收益还不稳定。重新朗读也改变了语速、停顿和表达方式。

## 华为云部署

2026年11月22日的部署记录采用Ubuntu22.04 x86_64、4vCPU和8GiB内存，产品通过HTTPS访问。Nginx转发请求，systemd管理服务，模型在CPU上运行。该实例的单任务实测中，8.19秒录音转换约需14.7秒。

### 服务安装

将项目放入`/opt/papervoice`，进入该目录，按前文Ubuntu步骤安装系统依赖，并在服务器上重新创建`.venv-core`、安装项目和准备产品资源。

```bash
cd /opt/papervoice
```

核对`deploy/papervoice.service`中的用户、工作目录和Python路径。默认路径下执行以下命令；已有`papervoice`用户时跳过第一条：

```bash
sudo adduser --system --group --home /var/lib/papervoice papervoice
sudo mkdir -p /opt/papervoice/outputs /var/cache/papervoice
sudo chown -R papervoice:papervoice /opt/papervoice /var/cache/papervoice
sudo cp deploy/papervoice.service /etc/systemd/system/papervoice.service
sudo systemctl daemon-reload
sudo systemctl enable --now papervoice
```

服务入口为`backend.api:app`，监听`127.0.0.1:8000`。安装服务前，结束同端口上手动启动的进程。

### HTTPS配置

在`deploy/nginx.conf`中设置两处`server_name`，填入`ssl_certificate`和`ssl_certificate_key`的实际路径。TLS证书需覆盖访问域名；使用IP访问时需覆盖对应IP。

部署配置已关闭公网`/cases`路径，案例通过本地服务浏览。

安装站点并校验配置：

```bash
sudo apt install -y nginx
sudo mkdir -p /var/www/letsencrypt
sudo cp deploy/nginx.conf /etc/nginx/sites-available/papervoice
sudo ln -sfn /etc/nginx/sites-available/papervoice /etc/nginx/sites-enabled/papervoice
# 停用Ubuntu默认站点，避免重复配置default_server
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx
```

华为云安全组及系统防火墙放行TCP80、443，8000端口用于服务器内部转发。上线后通过HTTPS完成一次录音或上传、三音色转换、试听、下载和删除，检查实际操作及文件访问。

## 运行检查

网页服务启动后，可执行三音色转换、会话隔离、下载和删除检查。跨平台输出按波形数值与样音比较：

```bash
.venv-core/bin/python tools/verify_product.py --base-url http://127.0.0.1:8000 --allow-numeric-preview-parity
```

后端与统计测试：

```bash
.venv-core/bin/python manage.py test
```

前端状态与播放器测试需要Node.js：

```bash
node tests/browser/test_product_state.cjs
node tests/browser/test_product_player.cjs
```

布局与录音流程测试使用GoogleChrome和Playwright。安装Chrome后，保持网页服务运行，在另一个终端执行：

```bash
npm --prefix tests/browser ci
node tests/browser/test_layout.cjs
node tests/browser/test_microphone.cjs
```

录音测试使用项目样音模拟麦克风输入，检查录制、取消、20秒自动停止及权限错误处理。

| 现象 | 处理 |
| --- | --- |
| 缺少`satools` | 执行`bash tools/setup.sh product`，补齐推理代码并安装本地包 |
| 模型文件缺失 | 执行对应产品或实验部分的资源准备命令，补齐文件 |
| 模型校验失败 | 将报错文件移出模型目录，再执行资源准备命令重新下载 |
| 网页模型未就绪 | 请求`http://127.0.0.1:8000/readyz`，`"ready":true`表示模型已加载 |
| 实验ASR未就绪 | 启动`.venv-asr/bin/python manage.py asr`，确认8001端口就绪 |
| 麦克风不可用 | 允许浏览器权限，使用本机回环地址或HTTPS |
| VCTK数据依赖缺失 | 执行`.venv-core/bin/python -m pip install -r experiments/bonus/validation/requirements-data.txt` |
| 整组运行提示目录已存在 | 归档提示的目标目录后重跑；继续现有实验使用“分阶段执行”入口 |

云端运行日志：

```bash
sudo journalctl -u papervoice -n 50 --no-pager
```

## 参考资料

- [Are disentangled representations all you need to build speaker anonymization systems?](https://www.isca-archive.org/interspeech_2022/pierre22_interspeech.html)，Interspeech2022：内容表示约束和说话人匿名化方法。

