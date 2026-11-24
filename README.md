# PaperVoice

PaperVoice 是基于 [SA-toolkit](https://github.com/deep-privacy/SA-toolkit) 公开模型的语音匿名化课程项目。本仓库包含可运行的网页、40 人主实验，以及单独列出的加分实验。匿名化模型和评价器使用公开预训练权重，项目没有重新训练这些模型。

## 目录

| 路径 | 用途 |
| --- | --- |
| `src/speaker_anon/` | 产品接口、音频处理、匿名化封装、ASR/ASV 评价与统计模块 |
| `src/speaker_anon/web/` | 网页与少量可试听样音 |
| `experiments/main/` | 40 人四条件主实验：运行、F0 扰动、统计和核验 |
| `experiments/bonus/` | 多段录音聚合风险实验 |
| `experiments/independent_combo/` | 独立 VCTK 语料上的候选组合方案 |
| `experiments/final_bonus_supplement/` | 独立语料的消融与最终复核 |
| `experiments/text_resynthesis/`、`pitch_template/`、`temporal_mitigations/` | 上述组合方案实际调用的三个方法模块 |
| `configs/` | 冻结实验协议、依赖和资源校验清单 |
| `tests/` | 核心逻辑与网页行为检查 |
| `results/` | 已发表主实验汇总表；完整原始证据需单独获取 |
| `tools/` | 固定上游源码和模型资源的下载、校验工具 |

`manage.py` 是统一入口；`experiments/catalog.json` 只列保留的实验。主实验与加分实验使用同一套核心模型与评价模块，但实验入口和证据各自独立。探索性分支没有进入此精简版；原桌面完整项目仍保留历史代码和结果。

## 安装与启动

需要 Python 3.10。模型体积较大，仓库不包含权重、公开语料、上游第三方源码或运行生成的音频。资源 URL、版本、大小和 SHA-256 见 `configs/resources.lock.json`。

### 权重获取

[百度网盘：PaperVoice 权重上传包](https://pan.baidu.com/s/1BQFzr-3dLAXJgb_mTaGBfQ)，提取码：`3t8k`。该文件夹的分享设置为永久有效，包含本项目使用的 22 个模型权重与配置文件，以及 `SHA256SUMS.txt` 校验清单；不包含 LibriSpeech 或 VCTK 语料。下载后先在文件夹内运行 `shasum -a 256 -c SHA256SUMS.txt`，全部显示 `OK` 后，将其中的 `models/` 和 `third_party/` 按原相对路径放到项目根目录。`third_party/SA-toolkit` 的其余源码仍须先按下文运行 `tools/bootstrap_source.py` 获取。

也可以使用以下**官方来源**，`manage.py resources` 会按 `configs/resources.lock.json` 下载并核对 SHA-256：

- 网页所需的 [VQ48 模型权重](https://github.com/deep-privacy/SA-toolkit/releases/download/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt)；对应配置文件也由资源命令下载。
- 主实验另需 [无 VQ 模型权重](https://github.com/deep-privacy/SA-toolkit/releases/download/hifigan_bn_tdnnf_wav2vec2_100h_aug_v1/final.pt) 和 [ResNet 声纹评价器](https://github.com/deep-privacy/SA-toolkit/releases/download/resnet_v1/final.jit)。
- ASR 评价权重及其余配置文件的固定下载地址见 `configs/resources.lock.json`；用 `python manage.py resources --scope evaluation` 获取。

独立文字重合成实验另需 Whisper/Piper 权重，固定版本和校验值见 `experiments/text_resynthesis/reader-sha256.json`，使用 `python experiments/text_resynthesis/fetch.py` 获取。这些权重与主实验资源分开。百度网盘镜像与上述官方来源对应；两个校验清单分别记录主实验资源和文字重合成资源的固定哈希。

```bash
python3.10 -m venv .venv-core
.venv-core/bin/python -m pip install -r configs/requirements-core.lock.txt
.venv-core/bin/python tools/bootstrap_source.py
PKWRAP_CPP_EXT=no .venv-core/bin/python -m pip install --no-build-isolation -e third_party/SA-toolkit/satools -e .
.venv-core/bin/python manage.py resources
.venv-core/bin/python manage.py serve
```

打开 <http://127.0.0.1:8000>。`/readyz` 表示匿名化模型已经加载；`/healthz` 只表示服务进程存活。网页支持录音或上传、选择三种目标声音、试听和下载。麦克风需要 localhost 或 HTTPS 页面。公开样音是界面演示材料，与实验语料分开。

## 主实验

输入为 LibriSpeech `test-clean` 的 40 位说话人、400 条语音；每人 3 条注册、7 条测试。四类条件为原音、作者的无 VQ 模型、VQ48 模型、VQ48 加 15 dB F0 扰动。F0 结果采用固定种子 2026、2027、2028 的均值。目标声音固定为 6081。WER 衡量内容识别，OA/AA EER 衡量固定声纹验证器在指定注册和测试条件下的区分能力。

| 条件 | WER ↓ | OA EER ↑ | AA EER ↑ |
| --- | ---: | ---: | ---: |
| 原音 | 1.88% | — | — |
| 无 VQ | 2.37% | 37.89% | 37.56% |
| VQ48 | 4.17% | 48.21% | 48.53% |
| VQ48 + F0，三种子均值 | 4.24% | 49.15% | 48.67% |

原音 OO EER 为 0.81%。VQ48 与无 VQ 是两套配套模型；两者差值不能单独归因于量化模块。F0 相对 VQ48 的 OA EER 差值为 +0.93 个百分点，95% 配对区间 [-0.31, 2.54]，不能据此认定有稳定提升。结果仅适用于固定语料、模型和评价协议。

```bash
.venv-core/bin/python manage.py experiment main40
.venv-core/bin/python manage.py experiment main40 prepare
.venv-core/bin/python manage.py experiment main40 run
.venv-core/bin/python manage.py experiment main40 verify
```

`run` 会进行真实推理，先准备资源与 LibriSpeech 数据。若已有原完整项目的证据，先复制到相同的 `outputs/benchmarks/` 路径再执行 `verify`。保存的证据内含源码哈希；本仓库整理了代码路径，因此历史证据的哈希核验可能要求使用原完整项目，不能把它解释成结果本身有误。不要用新运行覆盖历史证据。

## 加分实验

1. `multiutterance`：固定注册端，聚合 1、3、5 条同一人的匿名测试语音。VQ48 的 OA EER 从 48.21% 到 48.09%，AA EER 从 48.53% 到 41.67%；两种攻击条件要分别解释。
2. `independent-combo`：独立 VCTK 语料上对照 VQ48、文字重合成以及音高和停顿组合。组合方案 AA5 EER 点估计从 37.50% 到 47.50%，WER 从 7.63% 降到 6.02%；AA5 配对区间 [-2.14, 15.83] 仍跨零。
3. `final-bonus-supplement`：在同批独立语料上做消融；文字重合成解释了大部分 WER 下降，音高与停顿步骤没有得到稳定增量收益。

```bash
.venv-core/bin/python manage.py experiment
.venv-core/bin/python manage.py experiment multiutterance main
.venv-core/bin/python manage.py experiment multiutterance duration
.venv-core/bin/python manage.py experiment independent-combo verify
```

独立组合方案是研究命令行路径，网页默认仍使用作者 VQ48 路径。它调用 `text_resynthesis`、`pitch_template` 和 `temporal_mitigations`，所以这些模块一起保留。加分实验需要先获取相应语料、评价模型和本地证据；验证命令不会凭空生成缺失证据。

## 检查与来源

```bash
.venv-core/bin/python manage.py test
```

完整模型推理还需要上游固定提交 `22c298edfa3ef92accf347053cd00826702a2c0d`、清单中的权重及合适的运行环境。主实验使用 LibriSpeech；独立验证使用 VCTK 0.92。论文为 [Champion 等，Interspeech 2022](https://www.isca-archive.org/interspeech_2022/pierre22_interspeech.pdf)。目录设计参考了 [VoicePrivacy Challenge 的基线仓库](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026)，将推理入口、评价与资源准备清楚分开；具体方法仍以本项目冻结协议为准。第三方代码、模型、样音、字体和素材的来源见 `THIRD_PARTY_NOTICES.txt`。
