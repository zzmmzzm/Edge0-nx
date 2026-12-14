# Qwen4‑35B‑A3B on Jetson Orin NX

此分支通过 Edge0 CLI 启动 Strata 的 Qwen4 CUDA 后端和原生 CUDA 视觉编码器。
使用 Qwen4 UD-IQ2_XXS GGUF、独立 IQ4_NL PLE 表和 Top‑4 专家路由。
在 Orin NX 16 GB、Jetson Linux R36.5.2、CUDA 12.6、MAXN 上完成了实测。

## 构建和准备权重

需要 aarch64 Linux、CUDA Toolkit（含 nvcc 和 cuBLAS）、CMake、Ninja、C/C++ 编译器、
Git、curl、Python 3 和 venv。下载和打包期间大约需要 35 GiB 磁盘空间，另计构建目录。
默认安装到 `~/.local/share/edge0-nx-qwen4`，可用 `EDGE0_QWEN4_NX_HOME` 覆盖。
`CUDACXX` 可指定 nvcc，`EDGE0_QWEN4_BUILD_JOBS` 可调整构建并行度。

```bash
deploy/orin-nx/qwen4/build.sh
deploy/orin-nx/qwen4/pack.sh
deploy/orin-nx/qwen4/serve.sh
```

构建脚本固定 Strata v0.2.27 的提交 `117c554a849ee34b46be7055de552d32fb1aa2b1`。
打包脚本从公开发布目录下载两份 GGUF 分片和视觉权重，逐一校验 SHA‑256。
`QWEN4_GGUF_BASE_URL` 可指定保留相同文件路径和内容的镜像。
测速当时的文本部署包是 22.22 GiB，包含一个实验预路由器文件。独立视觉权重另占约 0.84 GiB。
本分支使用精确 Top‑4 路由。两次 NX 实验性预测预取启动期间发生失联及重启。

[Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[Strata v0.2.27](https://github.com/Niko1221/Strata/releases/tag/v0.2.27)

## 可选的分段融合预填充

常规构建完成后，可另外构建基于 Strata 0.1.79 的 SM87 CUDA 后端。此步骤需要 CMake 3.24 或更新版本。融合后端使用同一套 AeroEdge 权重、direct PLE、Top-4 路由、Edge0 网关和视觉编码器。

```bash
deploy/orin-nx/qwen4/build-fused.sh
EDGE0_QWEN4_NX_PREFILL=staged-fused deploy/orin-nx/qwen4/serve.sh
```

常驻 bbox 服务使用同一开关。在 `~/.config/edge0-nx-qwen4/server.env` 加入 `EDGE0_QWEN4_NX_PREFILL=staged-fused` 后重启用户服务。引擎日志的 `staged fused entry` 会显示实际选择的路径。

对于已在 `~/edge0-qwen4-nx` 安装了原生 MTP/DFlash2 部署的设备，`speculative.py` 支持原有启动参数和 `--nx-prefill staged-fused`。将本次构建的 `build-fused/strata` 安装为该部署的 `build/strata-bbox-fused` 即可复用既有 Edge0 启动器、视觉投影器和草稿模型。融合配置的 SSD 会话快照使用独立命名空间。

```bash
python3 deploy/orin-nx/qwen4/speculative.py qwen4-nx-dflash2 --nx-prefill staged-fused --nx-kv-cache ssd --port 18096
```

同一台 NX 上用同一套 448 px 权重、图像和提示词跑了 48 条配对请求，包含 32 条有标注的定位和 16 条纯运动请求。测速关闭推测解码与前缀复用。该结果来自 AeroEdge 的 448 px 条件答案前缀配置。

| 指标 | 原 AeroEdge | 融合预填充 |
| --- | ---: | ---: |
| 语言预填充 P50 | 3.42 秒 | 2.07 秒 |
| 端到端 P50 / P95 | 4.64 / 7.20 秒 | 3.23 / 5.76 秒 |
| 有目标合法单框 | 31/32 | 31/32 |
| IoU ≥ 0.50 / IoU ≥ 0.75 | 28/32 / 26/32 | 30/32 / 29/32 |
| 正确空框 | 5/16 | 5/16 |
| 纯运动请求误框 | 0/16 | 1/16 |

融合版是显式选项。MTP、DFlash2 和 SSD 快照恢复在板上另外完成验证。见[配对统计](benchmarks/staged-fused-prefill-nx.json)及[上游版本](https://github.com/Niko1221/Strata/releases/tag/v0.2.30)。

## 单图定位

服务默认监听 `127.0.0.1:18096`，可通过 `EDGE0_QWEN4_NX_PORT` 调整。
另开终端提交一张图片和目标名称。

```bash
nx_qwen4=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
"$nx_qwen4/.venv/bin/python" "$nx_qwen4/bbox-infer.py" ./image.jpg "狗"
```

客户端自动校正 EXIF 方向，保持宽高比并将长边缩放至最多 448 像素。
`bbox` 返回原图显示方向的像素坐标 `[左, 上, 右, 下]`，`[]` 表示模型报告没有目标。
默认在第一个框结束后停止生成。服务保持模型加载，每次请求重新编码该请求的图片。
按 Ctrl+C 结束服务。

## 常驻 bbox HTTP 服务

构建和打包完成后，在 NX 上运行安装脚本。运行该服务前结束手动启动的 `serve.sh`，后端使用回环端口 18096。

```bash
deploy/orin-nx/qwen4/install-service.sh
curl --fail http://127.0.0.1:18080/health
curl --fail -H 'Content-Type: image/jpeg' --data-binary @./image.jpg \
    'http://127.0.0.1:18080/v1/bbox?target=dog'
```

`POST /v1/bbox` 接收一张 JPEG、PNG 或 WebP，`target` 是 URL 编码后的目标名称。
`bbox` 返回原图显示方向像素坐标。返回 `[]` 表示模型报告没有目标，HTTP 422 表示模型输出没有可解析框。
服务同时处理一个推理请求。模型启动中时 `GET /health` 返回 HTTP 503。
用户服务随登录启动，需要设备开机即启动时可执行 `loginctl enable-linger "$USER"`。

可在 `~/.config/edge0-nx-qwen4/server.env` 设置 `EDGE0_BBOX_PORT`、`EDGE0_BBOX_HOST`
和 `EDGE0_BBOX_API_KEY`。绑定局域网地址时设置 API 密钥，请求携带
`Authorization: Bearer <key>`，修改后重启用户服务。

```bash
systemctl --user status edge0-qwen4-bbox
journalctl --user -u edge0-qwen4-bbox -f
systemctl --user stop edge0-qwen4-bbox
```

## NX 实测结果

| 负载 | 吞吐或耗时 |
| --- | ---: |
| 原版 Edge0 35B 纯文本，CPU，重复请求 | 9.52、9.74 token/s |
| Qwen4 纯文本，CUDA + mmap，重复请求 | 14.58 token/s |
| Qwen4 448 px 新图到 bbox，CPU 编码基线 | 23.23 秒 |
| Qwen4 448 px 新图到 bbox，CUDA 编码、256 预填充分块、首框停止 | **5.61 秒** |

同一组五张有人工标注的正样本，448 px 平均 IoU 为 0.934（基线）和 0.933（加速后）。
这两档也都对一张无目标图片返回空框。端到端时间是同机 HTTP 请求的中位数，包含客户端图像预处理。
原版 Edge0 35B 的板上 HTTP 接口拒收图片请求，返回 HTTP 400。

- [纯文本和多模态尺寸矩阵](benchmarks/edge0-nx-comparison.json)
- [新图片端到端测速、坐标和 IoU](benchmarks/bbox-fresh-pipeline-report.json)

`bench-nx.py` 的 `disk` 和 `cached` 模式可以复测 Qwen4 纯文本。
原版 `original` 模式和原版多模态探测需要另有原版 NX 部署，
可设置 `EDGE0_ORIGINAL_NX_ROOT` 指向该部署目录。
`bench-fresh-pipeline.py` 读取本地包含 `manifest.json` 的样本目录，
其中每条样本提供 `file`、`target` 和 0–1000 坐标系下的 `ground_truth`（无目标时为 null）。
