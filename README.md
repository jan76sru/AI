### 🚀 The Full-Stack AI & Accelerated Computing Reference (2026)

This repository provides a high-level technical reference for the modern AI and accelerated computing stack. It maps the foundational infrastructure layers to the higher-level application components, bridging the gap between raw hardware and intelligent agent workflows.

---

### 🏛️ The Full-Stack Reference

| Layer | Category | Component | Focus / Usage | License/Nature |
| --- | --- | --- | --- | --- |
| **Infrastructure** | **Hardware** | Blackwell, Hopper | Large-scale AI training & simulation | Proprietary (NVIDIA) |
|  | **Platforms** | [CUDA](https://developer.nvidia.com/cuda-zone), [Omniverse](https://developer.nvidia.com/usd) | Parallel compute & 3D orchestration | Proprietary (NVIDIA) |
|  | **Libraries** | [cuDNN](https://developer.nvidia.com/), [cuBLAS](https://developer.nvidia.com/) | Math & Deep Learning optimization | Proprietary (NVIDIA) |
| **Application** | **RAG Frameworks** | [LlamaIndex](https://www.llamaindex.ai/), [LangChain](https://www.langchain.com/), [Haystack](https://haystack.deepset.ai/) | Data retrieval & agent orchestration | Open Source (Apache 2.0) |
|  | **Vector DBs** | [Pinecone](https://www.pinecone.io/), [Milvus](https://milvus.io/), [Weaviate](https://weaviate.io/), [pgvector](https://github.com/pgvector/pgvector) | Vector storage & semantic search | SaaS / Open Source |
| **Intelligence** | **Model Tier** | Frontier, Open, SLMs | Cloud reasoning, privacy & edge | Varies (Closed/Open Weights) |

---

### 🔗 The Performance Bridge: Hardware to Intelligence

These components serve as the "glue" that bridges generic high-level code with hardware-specific optimizations, essential for production-grade deployments.

| Level | Category | Key Tool | Deployment Tier | Critical Benefit |
| --- | --- | --- | --- | --- |
| **Execution** | Model Optimization | [TensorRT](https://developer.nvidia.com/tensorrt) | Production | Dramatically reduces inference latency. |
| **Communication** | Distributed Compute | [NCCL](https://developer.nvidia.com/nccl) | Data Center | Essential for multi-GPU model training. |
| **Data Pipeline** | Storage Acceleration | [GPUDirect](https://developer.nvidia.com/gpudirect-storage) | High-Throughput | Bypasses CPU to feed GPUs faster. |

---

### 🛠️ Getting Started

* **Infrastructure:** Access hardware through major cloud providers (AWS, Azure, GCP).
* **Developer Tools:** Explore the [NVIDIA Developer Portal](https://developer.nvidia.com/) for SDKs and documentation.
* **Optimization:** Implement `TensorRT` and `NCCL` to transition research models to high-performance production workloads.
