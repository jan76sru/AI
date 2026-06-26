Here's the improved markdown:

---

# 🚀 Full-Stack AI & Accelerated Computing Reference (2026)

> A technical reference mapping the modern AI stack — from bare silicon to intelligent agent workflows. Built for engineers who need to understand the full picture, not just their layer.

---

## 📐 Architecture Overview

The stack is organized into four distinct layers. Each layer depends on the one below it — understanding these dependencies is what separates engineers who debug production AI systems from those who guess.

```
┌─────────────────────────────────────────────────────┐
│               INTELLIGENCE LAYER                    │
│         Frontier · Open-Weight · SLMs               │
├─────────────────────────────────────────────────────┤
│               APPLICATION LAYER                     │
│       RAG Frameworks · Vector DBs · Agents          │
├─────────────────────────────────────────────────────┤
│               PERFORMANCE BRIDGE                    │
│         TensorRT · NCCL · GPUDirect Storage         │
├─────────────────────────────────────────────────────┤
│              INFRASTRUCTURE LAYER                   │
│       Blackwell/Hopper · CUDA · cuDNN · cuBLAS      │
└─────────────────────────────────────────────────────┘
```

---

## 🏛️ Layer 1 — Infrastructure

The foundation. Everything above runs on top of these primitives.

### Hardware

| Component | Generation | Primary Use Case | Memory |
|---|---|---|---|
| **Blackwell (B100/B200)** | 2024–2026 | Large-scale training, MoE models | up to 192 GB HBM3e |
| **Hopper (H100/H200)** | 2022–2024 | Training & high-throughput inference | up to 141 GB HBM3 |
| **Ada Lovelace (RTX 40xx)** | 2022–2024 | Edge inference, fine-tuning, dev workstations | up to 48 GB GDDR6X |

> **Choosing hardware:** Use Blackwell for frontier-scale training runs. Use Hopper for production inference clusters. Use Ada Lovelace for development, fine-tuning, and edge deployment.

### Compute Platforms

| Platform | Purpose | Key Capability |
|---|---|---|
| [**CUDA**](https://developer.nvidia.com/cuda-zone) | Parallel compute foundation | Thread/block/grid programming model; underlies all GPU ML workloads |
| [**Omniverse / USD**](https://developer.nvidia.com/usd) | 3D simulation & robotics | Physics-accurate synthetic data generation for training vision/robotics models |
| [**RAPIDS**](https://rapids.ai/) | GPU-accelerated data science | Drop-in pandas/sklearn replacement; eliminates CPU bottlenecks in data pipelines |

### Math & Kernel Libraries

| Library | Handles | Why It Matters |
|---|---|---|
| [**cuDNN**](https://developer.nvidia.com/cudnn) | Convolutions, attention, normalization | Fused, hardware-optimized kernels used directly by PyTorch & TensorFlow |
| [**cuBLAS**](https://developer.nvidia.com/cublas) | Dense linear algebra (GEMM) | Matrix multiply performance is the heartbeat of transformer inference |
| [**cuSPARSE**](https://developer.nvidia.com/cusparse) | Sparse matrix operations | Critical for pruned/sparse models; reduces memory and compute at inference time |
| [**Thrust**](https://developer.nvidia.com/thrust) | Parallel algorithms (sort, reduce, scan) | STL-like GPU primitives; useful for custom CUDA kernel development |

---

## ⚙️ Layer 2 — Performance Bridge

The "glue" layer. Generic PyTorch code runs; *optimized* code ships to production. These tools close the gap.

| Component | Category | Deployment Tier | What It Does | Without It |
|---|---|---|---|---|
| [**TensorRT**](https://developer.nvidia.com/tensorrt) | Model Optimization | Production inference | Fuses ops, quantizes (INT8/FP8), compiles to hardware-specific kernels | 2–4× higher latency, more GPU memory |
| [**NCCL**](https://developer.nvidia.com/nccl) | Distributed Communication | Multi-GPU / Data Center | All-reduce, all-gather, broadcast across GPUs & nodes | Training at scale is impossible or severely bottlenecked |
| [**GPUDirect Storage**](https://developer.nvidia.com/gpudirect-storage) | Data Pipeline | High-throughput training | NVMe → GPU direct DMA, bypasses CPU & system RAM | CPU becomes the bottleneck feeding large datasets |
| [**Triton**](https://triton-lang.org/) | Custom Kernels | Research → Production | Python-level authoring of GPU kernels; used by PyTorch 2.x `torch.compile` | Hand-writing CUDA for every custom op |
| [**FlashAttention**](https://github.com/Dao-AILab/flash-attention) | Attention Optimization | LLM Training & Inference | Rewrites attention to be IO-bound instead of compute-bound | Attention is the dominant memory bottleneck for long contexts |

---

## 📦 Layer 3 — Application

Where most ML engineers spend most of their time.

### RAG & Orchestration Frameworks

| Framework | Best For | Differentiator | License |
|---|---|---|---|
| [**LlamaIndex**](https://www.llamaindex.ai/) | Data-heavy RAG pipelines | Best-in-class document connectors and index types | MIT |
| [**LangChain**](https://www.langchain.com/) | General agent & chain workflows | Largest ecosystem of integrations; most tutorials use it | MIT |
| [**Haystack**](https://haystack.deepset.ai/) | Production NLP pipelines | Pipeline-native design; strong for search and QA at scale | Apache 2.0 |
| [**DSPy**](https://dspy-docs.vercel.app/) | Prompt optimization | Replaces hand-written prompts with learned, optimized ones | MIT |
| [**LangGraph**](https://langchain-ai.github.io/langgraph/) | Stateful multi-agent systems | Graph-based control flow for complex agent loops | MIT |

### Vector Databases

| Database | Hosting | Best For | Notable Feature |
|---|---|---|---|
| [**Pinecone**](https://www.pinecone.io/) | Managed SaaS | Teams that want zero infra | Serverless tier; automatic scaling |
| [**Weaviate**](https://weaviate.io/) | Self-hosted / Cloud | Hybrid vector + keyword search | Built-in BM25 + vector fusion |
| [**Milvus**](https://milvus.io/) | Self-hosted / Cloud | Billion-scale collections | GPU-accelerated indexing (IVF, HNSW) |
| [**Qdrant**](https://qdrant.tech/) | Self-hosted / Cloud | Filtered vector search | Payload filtering at query time; Rust-native |
| [**pgvector**](https://github.com/pgvector/pgvector) | Self-hosted (Postgres) | Teams already on PostgreSQL | No new infra; ACID compliance |
| [**ChromaDB**](https://www.trychroma.com/) | Embedded / Self-hosted | Local dev, prototyping | Zero-config; runs in-process |

> **Choosing a vector DB:** For prototyping, use ChromaDB or pgvector. For production at moderate scale (<100M vectors), use Qdrant or Weaviate. For massive scale (>1B vectors) or fully managed, use Milvus or Pinecone.

### Serving & Inference Runtimes

| Tool | Role | Key Advantage |
|---|---|---|
| [**vLLM**](https://github.com/vllm-project/vllm) | LLM serving | PagedAttention for high-throughput batched inference |
| [**Ollama**](https://ollama.com/) | Local model serving | One-command model deployment; great for dev/edge |
| [**TGI (Text Generation Inference)**](https://github.com/huggingface/text-generation-inference) | LLM serving | HuggingFace-native; continuous batching + tensor parallelism |
| [**ONNX Runtime**](https://onnxruntime.ai/) | Cross-platform inference | Run PyTorch/TF models on CPU, GPU, or mobile |

---

## 🧠 Layer 4 — Intelligence (Model Tier)

| Tier | Examples | Strengths | Typical Deployment |
|---|---|---|---|
| **Frontier (Closed)** | GPT-4o, Claude 3.5/4, Gemini 2.0 | State-of-the-art reasoning, multimodal | API; cloud-only |
| **Open-Weight** | Llama 3.x, Mistral, Qwen 2.5, DeepSeek-V3 | Customizable, self-hostable, fine-tuneable | On-prem, cloud, or hybrid |
| **Small Language Models (SLMs)** | Phi-4, Gemma 3, SmolLM2 | Low latency, low cost, runs on edge hardware | Edge devices, mobile, embedded |

---

## 🔧 Development Toolchain

Essential tools that don't fit neatly into one layer but are used across all of them.

| Tool | Purpose |
|---|---|
| [**PyTorch**](https://pytorch.org/) | Primary research and production ML framework |
| [**Hugging Face**](https://huggingface.co/) | Model hub, datasets, `transformers` / `PEFT` / `trl` libraries |
| [**Weights & Biases**](https://wandb.ai/) | Experiment tracking, hyperparameter sweeps, model registry |
| [**DeepSpeed**](https://www.deepspeed.ai/) | ZeRO optimizer; enables training models larger than single-GPU memory |
| [**Axolotl**](https://github.com/OpenAccess-AI-Collective/axolotl) | Fine-tuning wrapper; simplifies FSDP, LoRA, QLoRA pipelines |

---

## ☁️ Cloud Provider Quick Reference

| Provider | GPU Offering | Notable AI Services |
|---|---|---|
| **AWS** | p4d (A100), p5 (H100), Trainium/Inferentia | SageMaker, Bedrock |
| **GCP** | A100, H100, TPU v4/v5 | Vertex AI, Cloud TPU |
| **Azure** | ND A100, H100 | Azure OpenAI Service, Azure ML |
| **CoreWeave** | H100, B100 (bare GPU cloud) | Best raw GPU availability for training |
| **Lambda Labs** | H100 clusters | Budget-friendly GPU cloud for research |

---

## 🗺️ Getting Started — by Role

**You're a researcher getting started:**
1. Set up a local environment with PyTorch + CUDA
2. Explore models via [Hugging Face Hub](https://huggingface.co/)
3. Track experiments with Weights & Biases
4. Access GPUs via Lambda Labs or a university cluster

**You're building a RAG application:**
1. Choose a framework: LlamaIndex (data-heavy) or LangChain (general)
2. Choose a vector DB: ChromaDB for local dev → Qdrant or Weaviate for production
3. Serve your LLM with vLLM or Ollama depending on scale
4. Add TensorRT-LLM if latency is a hard requirement

**You're optimizing a production system:**
1. Profile first: `torch.profiler` or NVIDIA Nsight Systems
2. Quantize with TensorRT (INT8/FP8) or `bitsandbytes`
3. Switch to FlashAttention if context length is long
4. Add NCCL-based tensor parallelism if a single GPU isn't enough
5. Optimize your data pipeline with GPUDirect Storage

---

## 📚 Key Resources

- [NVIDIA Developer Portal](https://developer.nvidia.com/) — SDKs, documentation, Deep Learning Institute
- [Hugging Face Docs](https://huggingface.co/docs) — Transformers, PEFT, datasets, model hub
- [PyTorch Documentation](https://pytorch.org/docs/) — Official reference and tutorials
- [Papers With Code](https://paperswithcode.com/) — Benchmarks, SOTA results, linked implementations
- [Practical AI Engineering](https://github.com/stas00/ml-engineering) — Stas Bekman's in-the-trenches ML engineering guide

---

*Last updated: June 2026 · Contributions welcome · Stars appreciated*
