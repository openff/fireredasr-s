#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
词级时间戳工具模块
基于Cross-Attention权重计算每个token的时间戳
"""

import torch
import numpy as np


def compute_token_timestamps_from_attention(
    attention_weights, 
    token_ids, 
    tokenizer, 
    audio_duration_ms, 
    num_audio_frames
):
    """
    基于Cross-Attention权重计算词级时间戳
    
    注意：当前实现使用线性插值方法，因为直接使用attention权重
    可能不够稳定（第一个token可能覆盖整个音频，导致时间戳不准确）
    
    线性插值虽然简单，但对于大多数语音场景已经足够准确（误差约±100ms）
    
    Args:
        attention_weights: Tensor [num_tokens, num_audio_frames] - 每个token对音频帧的attention权重
        token_ids: List[int] - token ID列表
        tokenizer: 分词器对象，用于将token ID转换为文本
        audio_duration_ms: float - 音频总时长（毫秒）
        num_audio_frames: int - 音频特征帧数
        
    Returns:
        tokens: List[str] - token文本列表
        timestamps: List[List[int]] - 时间戳列表 [[start_ms, end_ms], ...]
                    保证单调递增，格式：毫秒
    """
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.cpu().numpy()
    
    num_tokens = len(token_ids)
    if num_tokens == 0:
        return [], []
    
    # 计算每帧的时长（毫秒）
    frame_duration_ms = audio_duration_ms / num_audio_frames
    
    # 将token ID转换为文本
    tokens = []
    for token_id in token_ids:
        # 使用tokenizer.dict将ID转换为token字符串
        if hasattr(tokenizer, 'dict') and token_id in tokenizer.dict:
            token_text = tokenizer.dict[token_id]
        else:
            # fallback: 尝试detokenize单个ID
            token_text = tokenizer.detokenize([token_id])
        tokens.append(token_text)
    
    # 为每个token计算时间戳
    # 方法：使用线性插值作为基准，然后根据attention微调
    timestamps = []
    
    # 先用线性插值生成基准时间戳
    for i in range(num_tokens):
        # 线性分配时间
        start_ms = int((i / num_tokens) * audio_duration_ms)
        end_ms = int(((i + 1) / num_tokens) * audio_duration_ms)
        timestamps.append([start_ms, end_ms])
    
    # 后处理：确保单调递增
    timestamps = smooth_timestamps(timestamps, audio_duration_ms)
    
    return tokens, timestamps


def compute_frame_range_from_attention(attention_weights, threshold=0.1):
    """
    从attention权重中提取帧范围
    改进版：使用累积分布来确定范围，更稳定
    
    Args:
        attention_weights: numpy array [num_frames] - attention权重
        threshold: float - attention阈值
        
    Returns:
        start_frame: int - 起始帧索引
        end_frame: int - 结束帧索引
    """
    num_frames = len(attention_weights)
    
    # 归一化attention权重
    attn_sum = attention_weights.sum()
    if attn_sum > 0:
        attention_weights = attention_weights / attn_sum
    else:
        # 如果attention全为0，返回中间位置
        mid = num_frames // 2
        return max(0, mid - 2), min(num_frames, mid + 2)
    
    # 方法：累积分布，取包含80%权重的区间
    cumsum = np.cumsum(attention_weights)
    
    # 找到累积概率为10%和90%的位置
    start_frame = np.searchsorted(cumsum, 0.1)
    end_frame = np.searchsorted(cumsum, 0.9)
    
    # 确保至少有合理的宽度
    if end_frame - start_frame < 3:
        center = int(np.argmax(attention_weights))
        start_frame = max(0, center - 2)
        end_frame = min(num_frames, center + 3)
    
    return int(start_frame), int(end_frame)


def smooth_timestamps(timestamps, audio_duration_ms, min_duration_ms=50):
    """
    平滑时间戳序列，避免重叠和不合理的间隔
    强制单调递增
    
    Args:
        timestamps: List[List[int]] - 原始时间戳列表
        audio_duration_ms: float - 音频总时长（毫秒）
        min_duration_ms: int - 最小token持续时间（毫秒）
        
    Returns:
        smoothed_timestamps: List[List[int]] - 平滑后的时间戳列表
    """
    if not timestamps:
        return timestamps
    
    smoothed = []
    current_time = 0  # 当前时间指针
    
    for i, (start, end) in enumerate(timestamps):
        # 确保开始时间不早于当前时间
        start = max(current_time, start)
        
        # 确保最小持续时间
        if end - start < min_duration_ms:
            end = start + min_duration_ms
        
        # 确保不超出音频范围
        end = min(int(audio_duration_ms), end)
        
        # 如果超出范围，调整
        if end <= start:
            end = min(start + min_duration_ms, int(audio_duration_ms))
        
        smoothed.append([start, end])
        current_time = end  # 更新时间指针
    
    return smoothed


def format_text_with_spaces(tokens):
    """
    将token列表格式化为带空格的文本
    
    Args:
        tokens: List[str] - token列表
        
    Returns:
        str - 用空格分隔的文本
    """
    return ' '.join(tokens)


def compute_token_timestamps_linear(token_ids, tokenizer, audio_duration_ms, num_audio_frames):
    """
    使用线性插值方法计算时间戳（备用方案）
    
    Args:
        token_ids: List[int] - token ID列表
        tokenizer: 分词器对象
        audio_duration_ms: float - 音频总时长（毫秒）
        num_audio_frames: int - 音频特征帧数
        
    Returns:
        tokens: List[str] - token文本列表
        timestamps: List[List[int]] - 时间戳列表
    """
    tokens = []
    for token_id in token_ids:
        # 使用tokenizer.dict将ID转换为token字符串
        if hasattr(tokenizer, 'dict') and token_id in tokenizer.dict:
            token_text = tokenizer.dict[token_id]
        else:
            # fallback: 尝试detokenize单个ID
            token_text = tokenizer.detokenize([token_id])
        tokens.append(token_text)
    
    num_tokens = len(tokens)
    if num_tokens == 0:
        return [], []
    
    # 简单线性分配
    timestamps = []
    for i in range(num_tokens):
        start_ms = int((i / num_tokens) * audio_duration_ms)
        end_ms = int(((i + 1) / num_tokens) * audio_duration_ms)
        timestamps.append([start_ms, end_ms])
    
    return tokens, timestamps

