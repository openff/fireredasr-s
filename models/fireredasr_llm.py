import logging
import os
import random
import re

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from .fireredasr_aed import FireRedAsrAed
from .module.adapter import Adapter
from ..tokenizer.llm_tokenizer import DEFAULT_SPEECH_TOKEN, IGNORE_TOKEN_ID
from ..tokenizer.llm_tokenizer import LlmTokenizerWrapper
from ..utils.param import count_model_parameters


class FireRedAsrLlm(nn.Module):
    """
    FireRedASR-LLM 模型：基于大语言模型的语音识别系统

    架构组成:
        1. encoder: 语音编码器 (Conformer) - 将音频特征编码为高维表示
        2. llm: 大语言模型 (Qwen2-7B) - 理解语音特征并生成文本
        3. encoder_projector: 适配器 (Adapter) - 桥接encoder和llm的维度差异

    工作流程:
        音频特征 -> encoder -> encoder_projector -> 与文本prompt合并 -> llm -> 生成文本
    """

    @classmethod
    def load_encoder(cls, model_path):
        """
        从预训练的AED模型中加载语音编码器

        参数:
            model_path: AED模型checkpoint路径 (asr_encoder.pth.tar)

        返回:
            encoder: Conformer编码器实例（已加载预训练权重）
            encoder_dim: 编码器输出维度 (例如: 512)

        说明:
            - 只提取encoder部分，丢弃decoder
            - encoder的权重来自预训练的AED模型
            - 这样可以复用已经训练好的语音特征提取能力
        """
        assert os.path.exists(model_path)

        # 加载完整的AED模型checkpoint
        package = torch.load(model_path, map_location=lambda storage, loc: storage, weights_only=False)

        # 根据配置重建AED模型结构
        model = FireRedAsrAed.from_args(package["args"])

        # 加载预训练权重（strict=False允许部分加载）
        if "model_state_dict" in package:
            model.load_state_dict(package["model_state_dict"], strict=False)

        # 提取编码器部分
        encoder = model.encoder
        encoder_dim = encoder.odim  # 编码器输出维度

        return encoder, encoder_dim

    @classmethod
    def from_args(cls, args):
        """
        根据配置参数构建完整的 FireRedAsrLlm 模型

        参数:
            args: 模型配置对象，包含以下关键参数:
                - encoder_path: 编码器权重路径
                - llm_dir: LLM模型目录
                - freeze_encoder: 是否冻结编码器参数
                - freeze_llm: 是否冻结LLM参数
                - use_lora: 是否使用LoRA微调LLM
                - use_flash_attn: 是否使用Flash Attention
                - use_fp16: 是否使用半精度
                - encoder_downsample_rate: 编码器下采样率

        返回:
            FireRedAsrLlm 实例（包含encoder + llm + projector）

        构建步骤:
            1. 加载预训练的语音编码器
            2. 加载大语言模型（Qwen2-7B）
            3. 配置LoRA（可选）
            4. 创建分词器并配置特殊token
            5. 创建适配器（连接encoder和llm）
        """
        logging.info(args)
        logging.info("Build FireRedAsrLlm")

        # ============================================================
        # 步骤1: 构建语音编码器 (Speech Encoder)
        # ============================================================
        encoder, encoder_dim = cls.load_encoder(args.encoder_path)
        count_model_parameters(encoder)

        # 可选：冻结编码器参数（不参与训练）
        if args.freeze_encoder:
            logging.info(f"Frezee encoder")
            for name, param in encoder.named_parameters():
                param.requires_grad = False
            encoder.eval()  # 设置为评估模式

        # ============================================================
        # 步骤2: 配置注意力机制和数据类型
        # ============================================================
        if args.use_flash_attn:
            # Flash Attention 2: 更快的注意力实现
            attn_implementation = "flash_attention_2"
            if args.use_fp16:
                torch_dtype = torch.float16  # 半精度（节省显存）
            else:
                torch_dtype = torch.float32
        else:
            # 标准注意力实现
            attn_implementation = "eager"
            if args.use_fp16:
                torch_dtype = torch.float16
            else:
                torch_dtype = torch.float32

        # ============================================================
        # 步骤3: 加载大语言模型 (LLM)
        # ============================================================
        llm = AutoModelForCausalLM.from_pretrained(
            args.llm_dir,
            attn_implementation=attn_implementation,
            torch_dtype=torch_dtype,
        )
        count_model_parameters(llm)

        # ============================================================
        # 步骤4: LLM冻结或LoRA微调
        # ============================================================
        llm_dim = llm.config.hidden_size  # LLM的隐藏层维度（如4096）

        if args.freeze_llm:
            # 方案A: 完全冻结LLM（仅训练adapter）
            logging.info(f"Frezee LLM")
            for name, param in llm.named_parameters():
                param.requires_grad = False
            llm.eval()
        else:
            # 方案B: 使用LoRA进行参数高效微调
            if args.use_lora:
                from peft import LoraConfig, get_peft_model

                # LoRA配置：仅微调部分参数
                lora_config = LoraConfig(
                    r=64,  # LoRA秩（低秩矩阵维度）
                    lora_alpha=16,  # LoRA缩放系数
                    target_modules=[
                        # 选择要应用LoRA的模块
                        "q_proj",  # Query投影
                        "k_proj",  # Key投影
                        "v_proj",  # Value投影
                        "o_proj",  # Output投影
                        "up_proj",  # FFN上投影
                        "gate_proj",  # FFN门控投影
                        "down_proj",  # FFN下投影
                    ],
                    lora_dropout=0.05,  # Dropout比率
                    task_type="CAUSAL_LM",  # 任务类型：因果语言模型
                )
                llm = get_peft_model(llm, lora_config)
                llm.print_trainable_parameters()  # 打印可训练参数数量

        # ============================================================
        # 步骤5: 创建分词器并配置特殊token
        # ============================================================
        tokenizer = LlmTokenizerWrapper.build_llm_tokenizer(args.llm_dir)

        # 验证pad token配置
        assert tokenizer.pad_token_id == tokenizer.convert_tokens_to_ids("<|endoftext|>")

        # 配置LLM的特殊token ID
        llm.config.pad_token_id = tokenizer.pad_token_id
        llm.config.bos_token_id = tokenizer.convert_tokens_to_ids("<|im_start|>")  # 开始符
        llm.config.eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")  # 结束符
        llm.config.default_speech_token_id = tokenizer.convert_tokens_to_ids(
            DEFAULT_SPEECH_TOKEN  # "<speech>" token
        )

        # ============================================================
        # 步骤6: 构建投影器 (Projector/Adapter)
        # ============================================================
        # 作用：将encoder输出映射到LLM的输入空间
        # 同时进行下采样，减少序列长度
        encoder_projector = Adapter(
            encoder_dim,  # 输入维度（如512）
            llm_dim,  # 输出维度（如4096）
            args.encoder_downsample_rate  # 下采样率（如2，序列长度减半）
        )
        count_model_parameters(encoder_projector)

        # ============================================================
        # 步骤7: 返回构建好的模型实例
        # ============================================================
        return cls(encoder, llm, encoder_projector,
                   args.freeze_encoder, args.freeze_llm)

    def __init__(self, encoder, llm, encoder_projector,
                 freeze_encoder, freeze_llm):
        """
        初始化 FireRedAsrLlm 模型

        参数:
            encoder: 语音编码器（Conformer）
            llm: 大语言模型（Qwen2-7B）
            encoder_projector: 适配器（Adapter）
            freeze_encoder: 是否冻结编码器
            freeze_llm: 是否冻结LLM
        """
        super().__init__()
        self.encoder = encoder
        self.llm = llm
        self.encoder_projector = encoder_projector
        # args
        self.freeze_encoder = freeze_encoder
        self.freeze_llm = freeze_llm
        self.llm_config = llm.config

    def transcribe(self, padded_feat, feat_lengths, padded_input_ids, attention_mask,
                   beam_size=1, decode_max_len=0, decode_min_len=0,
                   repetition_penalty=1.0, llm_length_penalty=1.0, temperature=1.0):
        """
        执行语音识别推理（inference模式）

        工作流程：
            1. 语音编码：encoder将音频特征编码为高维表示
            2. 特征投影：projector将encoder输出映射到LLM空间并下采样
            3. 文本嵌入：将输入的prompt token转换为embedding
            4. 特征合并：将语音特征插入到prompt的<speech>位置
            5. LLM生成：使用beam search生成识别文本的token序列

        参数:
            padded_feat: 填充后的音频特征 [batch, max_time, feat_dim]
                        通常是Fbank特征（如80维梅尔频率倒谱系数）
            feat_lengths: 各音频的实际长度 [batch]
            padded_input_ids: 填充后的输入token IDs [batch, seq_len]
                             包含prompt模板，如："<speech>请转写音频为文字"
            attention_mask: 注意力掩码 [batch, seq_len]
                           标记哪些位置是有效token（1）或padding（0）

            beam_size: 束搜索宽度（1表示贪婪搜索）
            decode_max_len: 最大生成长度（0表示自动设置为speech_features长度）
            decode_min_len: 最小生成长度
            repetition_penalty: 重复惩罚系数（>1减少重复）
            llm_length_penalty: 长度惩罚系数
            temperature: 温度参数（<1更确定，>1更随机）

        返回:
            generated_ids: 生成的token序列 [batch, generated_len]
        """
        # ============================================================
        # 步骤1: 语音编码 (Speech Encoding)
        # ============================================================
        # encoder: Conformer编码器
        # 输入：padded_feat [batch, T_audio, feat_dim]
        # 输出：encoder_outs [batch, T_enc, encoder_dim]
        encoder_outs, enc_lengths, enc_mask = self.encoder(padded_feat, feat_lengths)

        # ============================================================
        # 步骤2: 特征投影与下采样 (Projection & Downsampling)
        # ============================================================
        # encoder_projector: 将encoder维度映射到LLM维度，并进行时序下采样
        # 输入：encoder_outs [batch, T_enc, encoder_dim]  如 [batch, 500, 512]
        # 输出：speech_features [batch, T_speech, llm_dim]  如 [batch, 250, 4096]
        #      (假设downsample_rate=2，序列长度减半)
        speech_features, speech_lens = self.encoder_projector(encoder_outs, enc_lengths)

        # ============================================================
        # 步骤3: 文本嵌入 (Text Embedding)
        # ============================================================
        # 将prompt的token IDs转换为LLM的embedding表示
        # 输入：padded_input_ids [batch, seq_len]  如 [batch, 20]
        # 输出：inputs_embeds [batch, seq_len, llm_dim]  如 [batch, 20, 4096]
        inputs_embeds = self.llm.get_input_embeddings()(padded_input_ids)

        # ============================================================
        # 步骤4: 合并语音特征和文本嵌入 (Merge Speech & Text)
        # ============================================================
        # 将<speech> token的位置替换为实际的语音特征
        # 输入：
        #   - speech_features [batch, T_speech, llm_dim]  如 [batch, 250, 4096]
        #   - inputs_embeds [batch, seq_len, llm_dim]  如 [batch, 20, 4096]
        # 输出：
        #   - inputs_embeds [batch, merged_len, llm_dim]  如 [batch, 269, 4096]
        #     其中 merged_len ≈ seq_len + T_speech - 1 (用T_speech个特征替换1个<speech> token)
        inputs_embeds, attention_mask, _ = \
            self._merge_input_ids_with_speech_features(
                speech_features.to(inputs_embeds.dtype),  # 确保数据类型一致
                inputs_embeds,
                padded_input_ids,
                attention_mask,
                speech_lens=speech_lens
            )

        # ============================================================
        # 步骤5: 设置生成参数
        # ============================================================
        # 如果未指定最大生成长度，默认为语音特征长度
        max_new_tokens = speech_features.size(1) if decode_max_len < 1 else decode_max_len
        max_new_tokens = max(1, max_new_tokens)

        # ============================================================
        # 步骤6: LLM自回归生成 (Autoregressive Generation)
        # ============================================================
        # 使用LLM的generate方法进行文本生成
        generated_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,  # 合并后的embedding输入
            max_new_tokens=max_new_tokens,  # 最多生成多少个新token
            num_beams=beam_size,  # 束搜索宽度
            do_sample=False,  # 不使用采样（确定性生成）
            min_length=decode_min_len,  # 最小生成长度
            top_p=1.0,  # nucleus sampling参数（1.0表示不使用）
            repetition_penalty=repetition_penalty,  # 重复惩罚
            length_penalty=llm_length_penalty,  # 长度惩罚
            temperature=temperature,  # 温度参数
            bos_token_id=self.llm.config.bos_token_id,  # 开始符ID
            eos_token_id=self.llm.config.eos_token_id,  # 结束符ID
            pad_token_id=self.llm.config.pad_token_id,  # 填充符ID
        )

        return generated_ids


    def _merge_input_ids_with_speech_features(
        self, speech_features, inputs_embeds, input_ids, attention_mask, labels=None,
        speech_lens=None
    ):
        """
        将语音特征合并到文本嵌入中（核心算法）

        功能：将prompt中的<speech> token替换为实际的语音特征向量序列

        示例：
            输入prompt: "<speech>请转写音频为文字"
            - token序列: [<speech>, 请, 转, 写, 音, 频, 为, 文, 字]  (9个token)
            - 假设speech_features有250个时间步

            输出：
            - 合并后序列: [feat1, feat2, ..., feat250, 请, 转, 写, 音, 频, 为, 文, 字]
              (共 250 + 8 = 258 个位置，原来的<speech> token被250个特征替换)

        参数:
            speech_features: 语音特征 [batch, speech_len, embed_dim]
                            如 [2, 250, 4096]
            inputs_embeds: 文本嵌入 [batch, seq_len, embed_dim]
                          如 [2, 20, 4096]
            input_ids: 原始token IDs [batch, seq_len]
                      包含<speech> token的ID
            attention_mask: 注意力掩码 [batch, seq_len]
            labels: 训练标签（推理时为None）
            speech_lens: 语音特征的有效长度（可选）

        返回:
            final_embedding: 合并后的嵌入 [batch, merged_len, embed_dim]
            final_attention_mask: 合并后的掩码 [batch, merged_len]
            final_labels: 合并后的标签（推理时为None）

        算法步骤:
            1. 找到所有<speech> token的位置
            2. 计算合并后的序列长度
            3. 为文本token计算新位置（考虑语音特征插入的偏移）
            4. 创建空的最终嵌入矩阵
            5. 填充文本token的嵌入
            6. 填充语音特征
            7. 处理padding位置

        改编自: https://github.com/k2-fsa/icefall/blob/master/egs/speech_llm/ASR_LLM/whisper_llm_zh/model.py
        """
        speech_lens = None  # 当前实现忽略此参数
        num_speechs, speech_len, embed_dim = speech_features.shape  # [batch, T_speech, D]
        batch_size, sequence_length = input_ids.shape  # [batch, seq_len]

        # ============================================================
        # 步骤1: 判断padding方向
        # ============================================================
        # 检查最后一列是否包含pad token
        # 如果不包含，说明使用的是左padding（left_padding=True）
        left_padding = not torch.sum(
            input_ids[:, -1] == torch.tensor(self.llm.config.pad_token_id)
        )

        # ============================================================
        # 步骤2: 找到<speech> token的位置
        # ============================================================
        # 创建布尔掩码，标记哪些位置是<speech> token
        special_speech_token_mask = input_ids == self.llm.config.default_speech_token_id
        # 统计每个样本中<speech> token的数量（通常每个样本只有1个）
        num_special_speech_tokens = torch.sum(special_speech_token_mask, dim=-1)

        # ============================================================
        # 步骤3: 计算合并后的最大序列长度
        # ============================================================
        # 每个<speech> token会被替换为 speech_len 个特征向量
        # 所以新增的长度 = (speech_len - 1) * num_speech_tokens
        max_embed_dim = (
            num_special_speech_tokens.max() * (speech_len - 1)  # 语音特征占用的额外长度
        ) + sequence_length  # 原始文本序列长度

        # 找到所有非<speech> token的位置
        batch_indices, non_speech_indices = torch.where(
            input_ids != self.llm.config.default_speech_token_id
        )

        # ============================================================
        # 步骤4: 计算文本token在合并序列中的新位置
        # ============================================================
        # 原理：每遇到一个<speech> token，后续的文本token需要向后偏移 (speech_len - 1) 个位置
        #
        # 示例：假设speech_len=3
        # 原始位置:     [0,    1,       2,   3,   4,   5]
        # 原始token:    [<s>, <speech>, 请,  转,  写,  音]
        # 掩码值:       [0,    1,       0,   0,   0,   0]
        # cumsum:       [0,    1,       1,   1,   1,   1]  (累积和)
        # 偏移量:       [0,    2,       2,   2,   2,   2]  (每个1变成speech_len-1=2)
        # 新位置:       [0,    3,       3,   4,   5,   6]  (原位置 + 偏移量 - 1)
        new_token_positions = (
            torch.cumsum((special_speech_token_mask * (speech_len - 1) + 1), -1) - 1
        )  # [batch, seq_len]

        # 如果使用左padding，需要额外偏移
        nb_speech_pad = max_embed_dim - 1 - new_token_positions[:, -1]
        if left_padding:
            new_token_positions += nb_speech_pad[:, None]  # offset for left padding

        # 提取非<speech> token的新位置
        text_to_overwrite = new_token_positions[batch_indices, non_speech_indices]

        # ============================================================
        # 步骤5: 创建最终的嵌入矩阵（初始化为零）
        # ============================================================
        final_embedding = torch.zeros(
            batch_size,
            max_embed_dim,
            embed_dim,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
        final_attention_mask = torch.zeros(
            batch_size,
            max_embed_dim,
            dtype=attention_mask.dtype,
            device=inputs_embeds.device,
        )
        if labels is not None:
            final_labels = torch.full(
                (batch_size, max_embed_dim),
                IGNORE_TOKEN_ID,  # -100，在loss计算中会被忽略
                dtype=input_ids.dtype,
                device=input_ids.device,
            )

        # ============================================================
        # 步骤6: 确保所有tensor在同一设备上
        # ============================================================
        target_device = inputs_embeds.device
        batch_indices, non_speech_indices, text_to_overwrite = (
            batch_indices.to(target_device),
            non_speech_indices.to(target_device),
            text_to_overwrite.to(target_device),
        )
        attention_mask = attention_mask.to(target_device)

        # ============================================================
        # 步骤7: 填充文本token的嵌入
        # ============================================================
        # 示例：原来token "请" 在位置2，现在在位置3（因为<speech>被展开了）
        # final_embedding[0, 3, :] = inputs_embeds[0, 2, :]
        final_embedding[batch_indices, text_to_overwrite] = inputs_embeds[
            batch_indices, non_speech_indices
        ]
        final_attention_mask[batch_indices, text_to_overwrite] = attention_mask[
            batch_indices, non_speech_indices
        ]
        if labels is not None:
            final_labels[batch_indices, text_to_overwrite] = labels[
                batch_indices, non_speech_indices
            ]

        # ============================================================
        # 步骤8: 填充语音特征
        # ============================================================
        # 创建布尔掩码，标记哪些位置应该填充语音特征
        speech_to_overwrite = torch.full(
            (batch_size, max_embed_dim),
            True,
            dtype=torch.bool,
            device=inputs_embeds.device,
        )
        # 已经填充文本的位置设为False
        speech_to_overwrite[batch_indices, text_to_overwrite] = False

        # 如果提供了speech_lens，只填充有效长度的语音特征
        if speech_lens is not None:
            speech_pad_position = speech_to_overwrite.cumsum(-1) <= speech_lens[:, None]

        # 排除左padding区域
        speech_to_overwrite &= speech_to_overwrite.cumsum(-1) - 1 >= nb_speech_pad[
            :, None
        ].to(target_device)

        # 验证语音特征数量是否匹配
        if speech_to_overwrite.sum() != speech_features.shape[:-1].numel():
            raise ValueError(
                f"The input provided to the model are wrong. The number of speech tokens is {torch.sum(special_speech_token_mask)} while"
                f" the number of speech given to the model is {num_speechs}. This prevents correct indexing and breaks batch generation."
            )

        # 填充语音特征到指定位置
        # speech_features: [batch, T_speech, D] -> reshape: [batch*T_speech, D]
        final_embedding[speech_to_overwrite] = (
            speech_features.contiguous().reshape(-1, embed_dim).to(target_device)
        )

        # 如果使用speech_lens，更新掩码
        if speech_lens is not None:
            speech_to_overwrite &= speech_pad_position

        # 更新attention mask（语音特征位置设为1）
        final_attention_mask |= speech_to_overwrite

        # ============================================================
        # 步骤9: 处理padding位置
        # ============================================================
        # 将原始padding位置对应的新位置清零
        batch_indices, pad_indices = torch.where(
            input_ids == self.llm.config.pad_token_id
        )
        indices_to_mask = new_token_positions[batch_indices, pad_indices]

        final_embedding[batch_indices, indices_to_mask] = 0

        if labels is None:
            final_labels = None

        return final_embedding, final_attention_mask, final_labels
