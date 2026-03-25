# Literature Tool (Local)

一个本地运行的学术文献发现与摘要工具。

它会根据 [science_background.md](science_background.md) 中的研究兴趣与关注作者，自动完成：

- 关键词提取（LLM）
- RSS 源发现与可用性检查（LLM + HTTP）
- 论文抓取与过滤（作者匹配 + 语义相似度）
- 摘要生成（RSS 元数据 + jina.ai 返回内容联合输入）
- 报告输出（带日期文件名）

## 项目结构

- [main.py](main.py): 主流程脚本
- [setup.sh](setup.sh): 一次性环境安装（micromamba）
- [run_local.sh](run_local.sh): 日常执行入口
- [science_background.md](science_background.md): 输入文件（研究兴趣 + 关注作者）
- [config.py](config.py): DeepSeek 配置（本地私有）
- [requirements.txt](requirements.txt): 依赖

运行后会生成：

- [extracted_keywords.json](extracted_keywords.json)
- [paper_sources.md](paper_sources.md)
- [filtered_papers.json](filtered_papers.json)
- [paper_report.md](paper_report.md)（最新）
- `paper_report_YYYY-MM-DD.md`（按日期归档）

## 前置条件

- 已安装 `micromamba`
- 推荐在 Git Bash 运行脚本

## 快速开始

1. 初始化环境（只需一次）

```bash
./setup.sh
```

2. 配置 DeepSeek

编辑 [config.py](config.py)，确认：

- `DEEPSEEK_API_KEY`
- `DEEPSEEK_BASE_URL`（推荐 `https://api.deepseek.com/v1`）

3. 准备输入

编辑 [science_background.md](science_background.md)，包含两个二级标题：

```md
## 研究兴趣
你的研究方向描述...

## 关注作者
- Author A
- Author B
```

4. 运行

```bash
./run_local.sh
```

## 处理逻辑

- 若 [science_background.md](science_background.md) 变化，或 [extracted_keywords.json](extracted_keywords.json) 不存在：
  重新提取关键词与作者。
- 若 [science_background.md](science_background.md) 变化，或 [paper_sources.md](paper_sources.md) 不存在：
  重新生成 RSS 源并校验。
- 抓取 RSS 后最多保留 50 篇论文元数据。
- 生成摘要时，会把“RSS 标题/摘要/元数据”和“jina.ai 返回内容”一起发送给模型，降低反爬页面误导风险。

## 常见问题

- `micromamba: cannot execute binary file`

  - 通常是 WSL/Linux 与 Windows 二进制混用导致。
  - 在 Git Bash 下运行通常更稳定。
- 关键词为空

  - 先运行 [test_llm_keywords.py](test_llm_keywords.py) 验证模型返回格式。
  - 建议关键词任务使用 `deepseek-chat`。

## 调试测试

```bash
RUN_LIVE_DEEPSEEK_TEST=1 \
DEEPSEEK_API_KEY='你的真实key' \
DEEPSEEK_BASE_URL='https://api.deepseek.com/v1' \
DEEPSEEK_MODEL='deepseek-chat' \
python -m unittest -v test_llm_keywords.py
```

测试会输出原始响应，并写入 `deepseek_keywords_raw_response.json`。
