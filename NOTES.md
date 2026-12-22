# 学习笔记：tenant-rag

> 所有数据只用 FDA 公开文档和合成数据，不用任何公司数据。`.env` 已被 `.gitignore` 忽略，永远不提交。

---

## 0. 环境配置

### 技术栈

| 部分 | 选型 |
|---|---|
| 数据库 | Docker：`pgvector/pgvector:pg17`，容器名 `pgvector-db`，本机端口 5435，库名 `rag` |
| Embedding | Bedrock Titan Text Embeddings V2（`amazon.titan-embed-text-v2:0`），1024 维，`normalize: true` |
| 对话模型 | Bedrock GPT-6.3 Astra，用 Converse API，**必须用 inference profile ID**（`us.openai.gpt-6.3-astra` 或 `global.openai.gpt-6.3-astra`） |
| 语言/运行 | TypeScript + tsx；依赖 `pg`、`dotenv`、`@aws-sdk/client-bedrock-runtime` |

### 步骤

**1. 启动数据库**

```bash
docker compose up -d          # 第一次启动会自动执行 db/schema.sql（建表 + 插入 3 个租户）
docker compose ps             # 等 STATUS 变成 healthy
```

- 端口绑定在 `127.0.0.1:5435`，只有本机能连，不会暴露到局域网。
- compose 里的密码只用于本地开发库，不要复用到任何真实环境。

**2. 验证数据库**

```bash
docker exec -it pgvector-db psql -U postgres -d rag
```

```sql
\dt                                   -- 应该看到 tenants、documents、chunks
SELECT extname FROM pg_extension;      -- 应该有 vector
SELECT * FROM tenants;                 -- 3 个租户
```

**3. AWS 准备**

- IAM 身份配置好，**设了 $20 预算提醒**
- Bedrock 控制台开通 Titan Embeddings V2 和 GPT-6.3 Astra 的模型访问

**4. Node 项目**

```bash
npm install
cp .env.example .env    # 如果还没有 .env.example，就自己建一个只写变量名的模板
```

`.env` 需要的变量（只记名字，不记值）：`AWS_REGION`、`DATABASE_URL`、`BEDROCK_EMBED_MODEL_ID`、`BEDROCK_CHAT_MODEL_ID`

**5. 跑通检查**

| 命令 | 作用 |
|---|---|
| `npm run dev` | hello.ts：连数据库、生成一个 embedding、调一次对话模型 |
| `npm run embedsim` | 概念 1 的 embedding 实验 |
| `npm run chunksim` | 概念 2 的 chunking 实验 |

---

## 1. Embedding

### 我的理解

- Embedding 把一段文字变成一个固定长度的向量（Titan V2：256 / 512 / 1024 维）。意思越接近，两个向量的方向越接近。
- 常用的三种度量：余弦相似度、内积、欧氏距离（L2）。
- 我调 Titan 时设了 `normalize: true`，向量长度都是 1，所以**余弦相似度 = 内积**。

### 实验：4 句话两两比较

句子：
1. informed consent in clinical trials
2. patient agreement before joining a study
3. medical device recall procedure
4. how to bake bread

**跑之前的预测**：1 和 2 最相似；3 和前两句有一点相似；4 最远，和其他句子的相似度接近 0。

**实际结果**（待填：从 `npm run embedsim` 的输出抄过来）

| 句子对 | 余弦相似度 |
|---|---|
| 1-2 |.484 |
| 1-3 |.174 |
| 1-4 | -0.012|
| 2-3 | .158|
| 2-4 | .032|
| 3-4 | .069|

**对照预测**（待填）：bread 那几对真的接近 0 吗？
是的
### 1024 维 vs 256 维

- 排名是否一致：（待填）不一致
- 分数整体变高还是变低：（待填）变低
- 存储：pgvector 每个向量约 `4 × 维度 + 8` 字节
  - 1024 维：4104 字节，1 万个 chunk 约 39 MB
  - 256 维：1032 字节，1 万个 chunk 约 10 MB
  - 这还不算 HNSW 索引的额外开销
- 结论：这个项目选哪个维度，为什么？（待填）

### 三种距离的关系（推导）

pgvector 运算符：`<=>` 余弦距离，`<#>` 负内积，`<->` L2 距离。

把 |a − b|² 展开：

```
|a − b|² = a·a − 2(a·b) + b·b = |a|² + |b|² − 2(a·b)
```

归一化后 |a| = |b| = 1，而且 cos = a·b / (|a||b|) = a·b，所以：

```
|a − b|² = 2 − 2cos    →    L2 = √(2 − 2cos)
```

| 运算符 | 等于 | cos 越大时 |
|---|---|---|
| `<=>` | 1 − cos | 越小 |
| `<#>` | −cos | 越小 |
| `<->` | √(2 − 2cos) | 越小 |

三个运算符都只由 cos 决定，并且都随 cos 增大而单调变小，所以 `ORDER BY` 排出来的顺序完全一样。

**反例（不归一化）**：a = [1, 0]，b = [10, 0]。两者方向相同，余弦距离是 0，但 L2 = 9。所以归一化这一步很关键。

pgvector 和 JS 结果的对照（待填：解除 embed-sim.ts 里加练 A 的注释后运行）。会有约 1e-7 的误差，因为 pgvector 用 float32 存储，JS 用 float64 计算。

### 对项目的影响

1. **建索引和查询要用同一个运算符**：HNSW 用 `vector_cosine_ops` 建，查询就必须写 `<=>`，否则索引不生效。第 4 周用 `EXPLAIN` 验证。
2. **归一化的向量用内积 `<#>` 最快**，因为不用计算向量长度。

---

## 2. Chunking

### 我的理解

- **块太大**：相似度被其他话题稀释；每次检索塞进 prompt 的 token 也更多，成本和延迟更高，重点容易被淹没。（注意：块越大，块数越少，向量存储反而更省，成本主要增加在生成阶段。）
- **块太小**：丢了上下文，单独一块看不出自己在讲什么，关联性变差。
- 块大小按 token 算（英文约 4 个字符 ≈ 1 个 token），常见范围 300–800 token。
- 每个块都要带元数据：tenant_id、文档、页码、章节标题。引用和租户隔离都靠这些。

### 实验：整篇 vs 分段 vs 单句

query：*What should a company do when a device has to be recalled?*

| 文本 | 相似度 |
|---|---|
| 整篇（三段合在一起） | 0.617 |
| 第 0 段（知情同意） | 0.097 |
| **第 1 段（器械召回）** | **0.682** |
| 第 2 段（网络安全） | 0.176 |
| 第 1 段第 1 句：A medical device recall is initiated when… | 0.664 |
| 第 1 段第 2 句：Firms should notify FDA and affected customers promptly. | 0.416 |
| 第 1 段重复 3 遍 | （待填） |
| 第 2 句加标题前缀：`Device recall: Firms should notify…` | 0.683（预测：会超过整段的 0.682） |

### 结论

1. **整篇比第 1 段低**（0.617 vs 0.682）：其他话题把意思平均掉了。
2. **整段为什么比两个单句都高**：query 问了两件事，「关于召回」和「要做什么」。第 1 句只覆盖召回，第 2 句只覆盖「做什么」，整段同时覆盖两者，所以分数最高。
3. **最关键的发现**：真正回答问题的是第 2 句（通知 FDA 和客户），但它单独成块时分数最低（0.416），因为看不出自己在讲召回。真实检索时它很可能排不进前 5，**答案会被切成一个检索不到的碎片**。
4. **分数的绝对值没意义，排名才有意义**：不相关的段落也有 0.1–0.2，不是 0。讲网络安全的段落（0.176）比讲知情同意的（0.097）高，因为它也出现了 device。所以不能设一个固定门槛来判断「相关」，第 4 周做拒答时要注意。

### 第 2 周的对比计划

- **切法 A**：固定长度 + 重叠
- **切法 B**：按 FDA 章节标题切，并把标题拼到块的开头
- **判断指标**：同一套评估题，比较 recall@5（正确的块有没有排进前 5）和 MRR（正确的块平均排第几），再看每个回答平均用了多少 token

---

## 3. 向量索引

### 我的理解

- **精确检索**：逐行计算距离再排序（执行计划里是 `Seq Scan` + `Sort`）。准确率 100%，数据量小没问题；数据量到了现实级别，耗时随行数线性增长，效率很低。
- **近似检索（ANN）**：只检查一小部分候选向量，不和每一行都比。候选里没覆盖到的真正近邻就漏掉了，用一点 recall 换速度。
- **HNSW**（Hierarchical Navigable Small World）：多层图。先在最上层的「高速公路」上跳，再逐层往下到「小路」找数据。空表也能建；建得慢、占内存多，但查询快、recall 高（仍然是近似结果）。recall 受 `hnsw.ef_search` 影响（默认 40，越大越准越慢）。
- **IVFFlat**（inverted file + flat，向量不压缩）：先用 k-means 分成 `lists` 个簇，查询时只搜最近的 `probes` 个簇。**必须先有数据才能建**；建得快、占空间少；recall 由 `probes` 决定，比 HNSW 更容易漏掉相关结果。
- **建索引和查询要用同一个运算符**：用 `vector_cosine_ops` 建的索引只对 `<=>` 生效，改用 `<->` 会退回 `Seq Scan`（实验第 6 步验证过）。

### 实验：5 万个随机 256 维向量

| 场景 | 耗时 | recall@10 |
|---|---|---|
| 全表扫描（冷） | 43 ms | 10 / 10 |
| 全表扫描（热） | 31–38 ms（`\timing`） | 10 / 10 |
| HNSW，`ef_search` = 40（热） | 3.1 ms | 3 / 10 |
| HNSW，`ef_search` = 200（热） | 11.3 ms | 6 / 10 |
| HNSW，`ef_search` = 10 | — | 3 / 10 |
| 建 HNSW 索引 | 18.4 秒 | — |

踩过的坑：
- 建完索引后的第一次查询是冷启动（36 ms），第二次才是 11 ms。**每种查询连跑 3 次，看后两次。**
- `SET hnsw.ef_search` 在当前会话里一直生效。忘了 `RESET`，后面的测速全被拖慢。
- `\timing` 的 `Time:` 包含网络往返；`EXPLAIN ANALYZE` 的 `Execution Time` 才是执行时间。对比时两边要用同一个指标。
- `actual time=3.027..3.063`：几乎全部时间花在返回第一行之前，HNSW 是先做完图搜索，再一次性返回结果。

### 结论

1. 5 万行时索引快了约 10 倍，但随机数据上默认参数只命中 3 / 10。**速度和 recall 要一起测**，只报其中一个没有意义。
2. `ef_search` 是速度和准确度的旋钮：从 40 调到 200，耗时多了约 3.6 倍，recall 翻倍。做法是先定 recall 目标（比如 ≥ 0.95），再找能达到目标的最小值。
3. 随机向量没有结构，是 ANN 最难的情况，测出来的 recall 偏悲观。**索引效果一定要用真实 embedding 测**（第 4 周）。
4. **我的项目现在不建索引**：几千个 chunk，精确检索只要几毫秒，建了索引反而变成近似结果。等精确检索的 P95 延迟超出目标（比如 > 100 ms，大概几十万行）再建。
5. **先批量导入、再建索引**，比往已有的 HNSW 里逐条插入快得多。5 万行已经要 18 秒。

### 多租户的坑（第 4 周要测）

`WHERE tenant_id = 'x' ORDER BY embedding <=> … LIMIT 5` 加上 HNSW 时，索引先找出大约 `ef_search` 个**全局**最近的候选，再按租户过滤。

- **不会泄露数据**：WHERE 照样生效，返回的每一行都属于正确的租户。防泄露靠 WHERE 和第 2 周的 RLS。
- **但结果会变少**（overfiltering）：候选里大多是别的租户，过滤后可能只剩 1–2 条甚至 0 条，用户看到「找不到」。这是 recall 问题。
- 解决办法：pgvector 0.8+ 的 `hnsw.iterative_scan`、按租户分区，或者小租户直接用精确检索。

## 4. 混合检索

### 我的理解

- **OR 更能纠正向量的错误**：向量排错时，OR 还能给正确文档投一票，把它拉回第 1 名。AND 经常返回空，这时只能由着向量的排名决定结果。
- **混合检索的作用是兜底**：向量已经答对时，加上关键词检索通常不会改变第 1 名；它的价值在某一路出错时才看得出来。
- **但兜底不是免费的**：如果关键词那一路漏掉了正确答案、却匹配到别的文档，本来对的结果也会被带偏（见下面的情况 C）。

### 为什么需要两种检索

| | 向量检索 | 关键词检索 |
|---|---|---|
| 判断依据 | 意思像不像 | 有没有出现这些词 |
| 擅长 | 同义改写（consent 和 patient agreement） | 编号、缩写、条款号（21 CFR Part 11、IDE） |
| 盲区 | 只差一个数字的编号 | 换了说法就找不到（company 和 Firms） |
| 失败时 | 总会返回 k 条，哪怕都不相关 | 可能一条都不返回 |

### AND 和 OR

`plainto_tsquery` 默认用 AND，所有词都要出现。召回问题会变成 `'compani' & 'devic' & 'recal'`，但文档里写的是 Firms，没有 company，所以一条都匹配不到。

| | AND | OR |
|---|---|---|
| 优点 | 精准，区分度高 | 不容易漏，能纠正向量的错误 |
| 缺点 | 自然语言提问常常返回空 | 混进只沾一个词的文档，区分度低 |

### RRF（Reciprocal Rank Fusion，倒数排名融合）

```
得分 = Σ 1 / (60 + 名次)        名次从 1 开始
```

- **为什么不直接把分数相加**：余弦相似度和 `ts_rank_cd` 的刻度不同，名次才可以比较。
- **60 的作用**：压平名次之间的差距，让「两路都认可」胜过「一路排第一」。
- **局限**：看不出第 1 名是遥遥领先还是险胜；可能平局；得分高不代表真的相关，不能用来判断「找没找到」。

### 实验 1：三个真实问题（3-hybrid-sim.ts）

文档：0 = Part 11，1 = Part 820，2 = 电子系统，3 = IDE，4 = 召回

| 问题 | 向量排名 | AND | OR | 向量+OR 第 1 名 | 向量+AND 第 1 名 |
|---|---|---|---|---|---|
| Part 11 | `[0,1,2,4,3]` | `[0]` | `[0, 1]` | 0 | 0 |
| IDE | `[3,2,1,4,0]` | `[3]` | `[3]` | 3 | 3 |
| 召回 | `[4,1,3,2,0]` | `[]` | `[4, 3, 1]` | 4 | 4 |

换成 AND 后第 1 名没有变，因为向量这一路自己就答对了。

### 实验 2：假设某一路出错（手写排名）

正确答案都是 doc 4。

| 情况 | 向量排名 | 关键词排名 | RRF 第 1 名 | 说明 |
|---|---|---|---|---|
| A. 向量错 + OR | `[0, 4, 3, 1, 2]` | `[4, 3, 1]` | **4（0.0325）** ✅ | doc 4 有两票（1/62 + 1/61），doc 0 只有一票（1/61） |
| B. 向量错 + AND | `[0, 4, 3, 1, 2]` | `[]` | 0（0.0164）❌ | AND 为空，等于只有向量在投票 |
| C. 向量对 + 关键词漏掉答案 | `[4, 3, 0, 1, 2]` | `[3, 1]` | 3（0.0325）❌ | 关键词没匹配到 doc 4，它只有一票，被 doc 3 反超 |

### 结论

1. **面对自然语言提问，默认用 OR 更稳妥**，再靠重排序（reranking）把只沾一个词的文档压下去（第 4 周）。
2. 混合检索多数时候是兜底，但也可能把对的改错，所以上线前要用评估集验证，不能默认它一定更好。
3. 5 个文档、3 个问题太少，证明不了哪种更好，要靠 Evals（概念 6）。
4. **两路检索都必须带 `WHERE tenant_id = …`**，漏掉任何一路都会泄露别的租户的数据（第 2 周再用 RLS 兜底）。

### 踩过的坑

- `pg.Client` 忘了 `connect()` 不会报错，查询会一直排队，看起来就是「卡住了」。
- `db.end()` 要等所有查询完成后再调用（放在 `finally` 里），否则报 `Connection terminated`。
- 把整个对象当参数传给 `$1`，`pg` 会转成 JSON，`name` 字段也参与了匹配，分数虚高。要传 `docs[i].text`。
- 数组下标从 0 开始，名次从 1 开始，RRF 里要 `+ 1`。
- 全文检索的分词：`ISO-13485` 会变成 `'-13485'`（负数），搜 `ISO 13485` 匹配不到；`not approved` 只剩 `'approv'`，否定词丢了。

## 5. RAG 每一步可能出的错（待学）

## 6. Evals（待学）

---

## 踩坑记录

- 12/21：embedding 报 `messages` 错误，原因是模型 ID 填错了
- 12/21：GPT-6.3 Astra 在 bedrock-runtime 上不支持区域内调用，必须用 inference profile ID（`us.` 或 `global.` 前缀）
- 12/22：之前笔记里 psql 命令写的是 `-d example_db`，实际库名是 `rag`（看 docker-compose.yml 的 `POSTGRES_DB`）
- 注意：`db/schema.sql` 只在数据卷**第一次初始化**时自动执行。以后改了 schema，要么手动在 psql 里执行，要么 `docker compose down -v` 删掉数据卷重来（会清空所有数据）
- 实验代码：同一批句子的 embedding 只算一次再复用，Titan 按 token 收费

---

## 术语表

### 检索

| 缩写 | 全称 | 解释 |
|---|---|---|
| RAG | Retrieval-Augmented Generation，检索增强生成 | 先从资料里找出相关内容，再让模型根据它回答 |
| LLM | Large Language Model，大语言模型 | 负责生成回答的模型，本项目用 GPT-6.3 Astra |
| ANN | Approximate Nearest Neighbor，近似最近邻 | 只检查一部分向量，用少量准确度换速度 |
| HNSW | Hierarchical Navigable Small World，分层可导航小世界图 | 一种 ANN 索引，从稀疏的上层图逐层跳到底层 |
| IVFFlat | Inverted File + Flat，倒排文件加原始向量 | 一种 ANN 索引，先分簇，只搜最近的几个簇；Flat 指向量不压缩 |
| L2 | L2 norm，欧氏距离 | 两点之间的直线距离 |
| RRF | Reciprocal Rank Fusion，倒数排名融合 | 合并多路检索：每路得分 `1 / (60 + 名次)`，再相加。只看名次，不看原始分数 |

### 关键词检索

| 缩写 | 全称 | 解释 |
|---|---|---|
| `tsvector` / `tsquery` | text search vector / query | 处理后的文档 / 处理后的问题。这里的 vector 是「词 + 位置」的列表，和 embedding 向量无关 |
| `ts_rank_cd` | text search rank, cover density（覆盖密度） | 打分时考虑命中的词挨得有多近 |
| GIN | Generalized Inverted Index，通用倒排索引 | 记录每个词出现在哪些行，像书末的索引页 |
| IDF | Inverse Document Frequency，逆文档频率 | 越少文档包含的词，权重越高 |
| BM25 | Best Matching 25 | 关键词打分的业界标准，综合了 IDF、词频和文档长度。Postgres 不自带 |

### 评估和工程

| 缩写 | 全称 | 解释 |
|---|---|---|
| recall@k | 前 k 个结果的召回率 | 该找到的内容，有多少出现在前 k 个里。和「器械召回」的 recall 只是同一个英文词 |
| MRR | Mean Reciprocal Rank，平均倒数排名 | 每道题取第一个正确结果名次的倒数，再求平均。RRF 用来合并结果，MRR 用来评估结果 |
| P95 | 95th percentile，第 95 百分位 | 95% 的请求都比这个时间快，比平均值更能反映慢请求 |
| RLS | Row-Level Security，行级安全 | 由数据库强制限制能看到哪些行，代码漏写 `WHERE` 也不会泄露 |

### 法规

| 缩写 | 全称 | 解释 |
|---|---|---|
| FDA | Food and Drug Administration | 美国食品药品监督管理局 |
| 21 CFR | Code of Federal Regulations, Title 21 | 美国联邦法规第 21 篇，管食品和药品 |
| Part 11 / Part 820 | 21 CFR 下的两个部分 | 电子记录和电子签名 / 医疗器械质量体系 |
| IDE | Investigational Device Exemption，研究用器械豁免 | 允许未上市的器械用于临床研究 |
| 510(k) | 《联邦食品、药品和化妆品法》第 510(k) 条 | 器械上市前通知，证明和已上市的器械实质等同 |
| SBOM | Software Bill of Materials，软件物料清单 | 列出软件里用到的所有组件和版本 |
