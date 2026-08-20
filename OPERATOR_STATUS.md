# Flagtests 算子集成状态报告

## 已集成算子 (FlagOS 已实现，Flagtests 已接入)

| 算子名 | 来源库 | 实际函数 | 状态 |
|--------|--------|----------|------|
| flash_mla | flaggems_vllm | flash_mla | ✅ |
| flash_mla_with_kvcache | flaggems_vllm | flash_mla_with_kvcache | ✅ |
| flash_mla_with_kvcache_fp8 | flaggems_vllm | flash_mla_with_kvcache (混合精度) | ✅ |
| fused_moe | flaggems_vllm | outplace_fused_experts | ✅ |
| moe_sum | flaggems_vllm | moe_sum | ✅ |
| topk_softplus_sqrt | flaggems_vllm | topk_softplus_sqrt | ✅ |
| silu_and_mul_with_clamp | flaggems_vllm | silu_and_mul_with_clamp | ✅ |
| swiglu | flaggems_vllm | swiglu | ✅ |
| fused_q_kv_rmsnorm | flaggems_vllm | fused_q_kv_rmsnorm | ✅ |
| fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert | flaggems_vllm | fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert | ✅ |
| indexer_k_quant_and_cache | flaggems_vllm | indexer_k_quant_and_cache | ✅ |
| cp_gather_indexer_k_quant_cache | flaggems_vllm | cp_gather_indexer_k_quant_cache | ✅ |
| fp8_fp4_paged_mqa_logits | flaggems_vllm | fp8_fp4_paged_mqa_logits | ✅ |
| mhc_pre | flaggems_vllm | mhc_pre | ✅ |
| mhc_post | flaggems_vllm | mhc_post | ✅ |
| pack_seq_triton | flaggems_vllm | pack_seq_triton | ✅ |
| unpack_seq_triton | flaggems_vllm | unpack_seq_triton | ✅ |
| top_k_per_row_prefill | flaggems_vllm | top_k_per_row_prefill | ✅ |
| top_k_per_row_decode | flaggems_vllm | top_k_per_row_decode | ✅ |
| combine_topk_swa_indices | flaggems_vllm | combine_topk_swa_indices | ✅ |
| compute_global_topk_indices_and_lens | flaggems_vllm | compute_global_topk_indices_and_lens | ✅ |

## FlagOS 未实现算子 (三个仓库均无独立实现)

| 算子名 | 说明 | 备注 |
|--------|------|------|
| causal_conv1d_prefill | Mamba CausalConv1D prefill (整序列因果卷积) | 无专用kernel，可用 flag_gems.conv1d + left-pad 模拟但非专用实现 |
| causal_conv1d_decode | Mamba CausalConv1D decode (单步更新 conv_state) | ARM 有 patch_qwen3_5_conv1d.py 但仅 ARM TLE，GPU 无实现 |
| selective_scan | Mamba selective scan (SSM 核心算子) | 三仓均无 |
| mamba_chunk_scan | Mamba2 chunk scan | 三仓均无 |
| gated_delta_rule_prefill | Gated Delta Rule prefill (Qwen3.5/GDN) | flag_attn 有 gated_delta_rule，待接入 |
| chunk_gated_delta_rule | Chunk Gated Delta Rule | flag_attn 有 chunk_gated_delta_rule，待接入 |

## FlagOS 已实现但 Flagtests 尚未接入的算子

### flag_gems (FlagGems)

| 算子名 | 说明 |
|--------|------|
| rmsnorm | RMS Normalization |
| rms_norm | RMS Norm (forward) |
| add_rms_norm | Add + RMSNorm 融合 |
| fused_add_rms_norm | Fused Add + RMSNorm |
| layer_norm | Layer Normalization |
| apply_rotary_pos_emb | RoPE 旋转位置编码 |
| GemsRope / mrope | RoPE / Multi-head RoPE |
| silu_and_mul | SiLU + Mul |
| gelu_and_mul | GeLU + Mul |
| softmax | Softmax |
| scaled_dot_product_attention | PyTorch SDPA 替代 |
| fp8_matmul | FP8 矩阵乘 |
| w8a8_block_fp8_matmul | W8A8 Block FP8 GEMM |
| per_token_group_quant_fp8 | Per-token group FP8 量化 |
| act_quant_triton | Activation quantization |
| topk | Top-K |
| topk_softmax | TopK + Softmax (MoE router) |
| grouped_topk | Grouped TopK (MoE) |
| moe_align_block_size | MoE block size对齐 |
| fp8_fp4_mega_moe | FP8/FP4 Mega MoE |
| router_gemm | MoE Router GEMM |
| gather_block_quantized | 量化块 gather |
| skip_layer_norm | Skip + LayerNorm |
| matmul_bias_activation | MatMul + Bias + Activation 融合 |

### flag_attn (FlagAttention)

| 算子名 | 说明 |
|--------|------|
| flash_attention | Flash Attention (标准) |
| flash_attention_split_kv | Flash Attention Split KV |
| paged_attention | Paged Attention |
| piecewise_attention | Piecewise Attention |
| gated_delta_rule | Gated Delta Rule (Qwen3.5 GDN) |
| chunk_gated_delta_rule | Chunk Gated Delta Rule |

### flaggems_vllm (FlagGems-vllm) — 还有更多未接入

| 算子名 | 说明 |
|--------|------|
| fused_indexer_q_rope_quant | Q RoPE + 量化融合 |
| fused_inv_rope_fp8_quant | 逆RoPE + FP8量化融合 |
| dequantize_and_gather_k_cache | Dequant + Gather KV |
| stage_deepseek_v4_mega_moe_inputs | DeepSeek-V4 MegaMoE 输入预处理 |
| dispatch_fused_moe_kernel | Fused MoE kernel 分发 |

---

*生成时间: 2026-08*
*环境: FlagGems 5.3.4 / FlagGems-vllm / flag_attn 0.1.dev80*
