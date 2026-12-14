# 中文电商售前智能导购 Agent 与评测体系（二次开发分支）

> **开源致谢与协议说明**  
> 本仓库 Fork 自 [tomlin7/ecommerce-chatbot](https://github.com/tomlin7/ecommerce-chatbot)（S-TORE，**MIT License**）。完整保留原项目的 Next.js 前端、Flask 后端、LangChain 工具编排、Pinecone 向量检索与原始 `LICENSE`。

## 为什么做这次电商场景二次开发？

上游版本提供了一个完整的前后端电商导购框架，但在实际中文电商售前落地中存在三个核心缺口：
1. **缺少中文售前意图路由与预算抽取**：用户常以「预算 500 左右送男朋友」「2000 以内轻薄本」「两款怎么对比」等模糊口语提问，单一通用 Prompt 容易漏掉筛选条件；
2. **缺少价格与库存防幻觉校验（Guardrail）**：大模型在多轮导购中容易编造促销价、记错单价或把缺货商品说成现货，直接影响客诉与转化信任；
3. **上线前缺少自动化评测集**：改完 Prompt 或换模型后，难以量化意图命中率与幻觉拦截率是否回退。

## 本分支新增能力

| 模块 | 文件路径 | 核心能力 |
|---|---|---|
| 中文售前意图路由 & 预算抽取 | `server/services/cn_shopping_guide.py` | 自动识别 6 类电商售前意图（送礼、预算筛选、参数对比、适配咨询、加购促单、泛探索）并抽取价格区间 |
| 价格/库存防幻觉审计器 | `server/services/cn_shopping_guide.py` | `verify_grounded_response()` 逐项核对回复中的报价与库存承诺，精准拦截编造价格与缺货误导 |
| 多商品结构化对比表 | `server/services/cn_shopping_guide.py` | `compare_products()` 生成标准 Markdown 对比卡片，控制选择过载 |
| 线上导购链路无侵入接入 | `server/services/chat_service.py` | 中文提问自动切换中文防幻觉导购 Prompt，并在返回结果中附带 `intent` 与 `groundingAudit` 观测字段 |
| 离线 10 用例导购评测集 | `server/eval/shopping_eval.py` | 无需外部 API Key，一键跑通意图准确率、预算抽取率、工具命中率与幻觉拦截率回归评测 |

## 快速运行单元测试与离线评测

```bash
# 运行中文导购与防幻觉单元测试
python3 -m unittest discover -s server/tests -v

# 运行 10 组中文电商售前场景离线评测集
python3 server/eval/shopping_eval.py
```

## 原仓库与许可证

- 上游项目：[tomlin7/ecommerce-chatbot](https://github.com/tomlin7/ecommerce-chatbot)
- 开源协议：[MIT License](LICENSE)
- 原英文说明见 [README.md](README.md)
