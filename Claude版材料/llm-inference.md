# 大模型推理优化与部署知识点与面试题

## 一、推理性能指标

### 1.1 核心指标
| 指标 | 定义 | 重要性 |
|------|------|--------|
| Latency | 首token延迟(TTFT) + 每token延迟 | 用户体验 |
| Throughput | 每秒处理token数 | 服务成本 |
| 显存占用 | 模型+KV Cache+激活 | 硬件要求 |

### 1.2 显存占用分析
```
总显存 ≈ 模型参数 + KV Cache + 激活值

7B模型(fp16): 
- 参数: 7B × 2 bytes = 14GB
- KV Cache: 与batch_size和seq_len相关
```

---

## 二、核心优化技术

### 2.1 KV Cache优化

**基本原理**
- 缓存历史token的K、V矩阵
- 新token只计算自己的QKV
- 避免重复计算，生成速度提升数倍

**显存占用**
```
KV Cache = 2 × n_layers × n_heads × head_dim × seq_len × batch_size × dtype_size
```

**优化方法**
| 方法 | 原理 | 效果 |
|------|------|------|
| MQA | 多查询共享KV | 显存降低n_heads倍 |
| GQA | 分组共享KV | 平衡效果与效率 |
| PagedAttention | 分页管理KV | 内存碎片减少 |
| KV Cache量化 | INT8/INT4存储 | 显存减半或更多 |

### 2.2 模型量化

**量化类型**
- **W8A8**：权重和激活都量化到INT8
- **W4A16**：权重INT4，激活保持FP16
- **混合精度**：敏感层保持高精度

**常用方法**
| 方法 | 特点 |
|------|------|
| GPTQ | 基于Hessian的逐层量化 |
| AWQ | 激活感知的权重量化 |
| SmoothQuant | 平滑激活分布 |
| GGUF | llama.cpp格式，CPU友好 |

### 2.3 Flash Attention
- 分块计算attention，减少HBM读写
- SRAM中完成softmax
- 精确计算，无精度损失
- 显存O(N)而非O(N²)

### 2.4 投机解码 (Speculative Decoding)
```
流程：
1. 小模型快速生成K个token草稿
2. 大模型并行验证K个token
3. 接受正确的前缀，拒绝错误位置后的token
4. 大模型从拒绝位置重新采样
```
- 加速比：通常1.5-3倍
- 无质量损失

### 2.5 Continuous Batching
- 传统batching：等所有请求完成才处理新请求
- Continuous batching：请求完成立即释放，新请求立即加入
- 显著提升吞吐量

---

## 三、推理框架

| 框架 | 特点 | 适用场景 |
|------|------|----------|
| vLLM | PagedAttention，高吞吐 | 生产部署 |
| TensorRT-LLM | NVIDIA优化，极致性能 | NVIDIA GPU |
| llama.cpp | CPU推理，GGUF格式 | 边缘设备 |
| Ollama | 易用，本地部署 | 个人使用 |
| TGI | HuggingFace出品 | 快速原型 |

---

## 四、常见面试题

### Q1: vLLM的PagedAttention原理是什么？
**答：** 借鉴操作系统的虚拟内存思想：
1. 将KV Cache划分为固定大小的block
2. 用block table记录每个序列的block映射
3. 按需分配block，避免预分配浪费
4. 支持copy-on-write，beam search共享前缀

优势：显存利用率从50%提升到95%以上，支持更大batch。

### Q2: 量化会损失多少精度？如何减少损失？
**答：**
- **INT8量化**：通常精度损失<1%
- **INT4量化**：损失3%-5%，某些任务可能更大

减少损失的方法：
1. 使用校准数据集进行量化
2. 敏感层保持高精度
3. AWQ/GPTQ等先进量化方法
4. 量化感知训练

### Q3: 如何估算推理显存需求？
**答：**
```
显存 = 模型参数 + KV Cache + 激活值 + 框架开销

例：7B模型，batch=16，seq=2048
- 参数(fp16): 7B × 2B = 14GB
- KV Cache: 2 × 32层 × 32头 × 128dim × 2048 × 16 × 2B ≈ 8GB
- 其他: ~2GB
- 总计: ~24GB
```

### Q4: 推理延迟的瓶颈在哪里？
**答：**
- **Prefill阶段**：计算密集，受算力限制
- **Decode阶段**：内存密集，受带宽限制

优化方向：
- Prefill：算子融合、Flash Attention
- Decode：KV Cache优化、投机解码、连续批处理

### Q5: 什么是Tensor Parallel和Pipeline Parallel？
**答：**
- **Tensor Parallel(TP)**：将单层权重切分到多卡，需要AllReduce通信。降低单卡显存，增加通信开销。
- **Pipeline Parallel(PP)**：将不同层放到不同卡，前向/反向需要顺序执行。降低通信，但有气泡。

推理中常用TP，因为延迟更低。

### Q6: MQA/GQA是什么？
**答：**
- **MQA (Multi-Query Attention)**：所有query head共享一个KV head。KV Cache减少到1/n_heads。
- **GQA (Grouped Query Attention)**：query head分组，每组共享一个KV head。在效果和效率之间平衡。

GQA是主流选择，如LLaMA 2/3使用。

### Q7: 如何做在线服务的负载均衡？
**答：**
1. **请求路由**：根据模型、显存、队列长度分配
2. **动态批处理**：合并请求提升吞吐
3. **优先级队列**：VIP用户优先处理
4. **限流降级**：过载时拒绝或返回缓存
5. **自动扩缩容**：根据负载调整实例数

### Q8: 模型部署的常见架构？
**答：**
```
用户请求 → 负载均衡 → API网关 → 推理服务集群
                              ↓
                        多个推理实例(vLLM/TGI)
                              ↓
                         GPU集群
```
关键组件：
- 网关：限流、认证、路由
- 队列：请求缓冲、异步处理
- 监控：延迟、吞吐、错误率
- 日志：请求追踪、问题排查

---

## 五、实践建议

### 5.1 部署Checklist
- [ ] 选择合适的量化精度
- [ ] 配置适当的batch size
- [ ] 启用KV Cache优化
- [ ] 设置合理的max_tokens
- [ ] 配置监控和告警
- [ ] 压测确定服务容量

### 5.2 常见问题排查
| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| OOM | batch过大或seq过长 | 减小batch，限制max_length |
| 延迟高 | 计算瓶颈或排队 | 扩容或优化batching |
| 吞吐低 | batch太小 | 增大batch，continuous batching |
| 输出质量下降 | 量化损失 | 使用更高精度或微调 |
