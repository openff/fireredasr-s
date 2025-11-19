import os
import time

import torch

from ..data.asr_feat import ASRFeatExtractor
from .fireredasr_aed import FireRedAsrAed
from .fireredasr_llm import FireRedAsrLlm
from ..tokenizer.aed_tokenizer import ChineseCharEnglishSpmTokenizer
from ..tokenizer.llm_tokenizer import LlmTokenizerWrapper
from .timestamp_utils import (
    compute_token_timestamps_from_attention,
    compute_token_timestamps_linear,
    format_text_with_spaces
)


class FireRedAsr:
    @classmethod
    def from_pretrained(cls, asr_type, model_dir):
        assert asr_type in ["aed", "llm"]

        cmvn_path = os.path.join(model_dir, "cmvn.ark")
        feat_extractor = ASRFeatExtractor(cmvn_path) 

        if asr_type == "aed":
            model_path = os.path.join(model_dir, "model.pth.tar") #包含模型结构和权重的PyTorch文件
            dict_path =os.path.join(model_dir, "dict.txt") # 词汇表文件，将token映射到ID
            spm_model = os.path.join(model_dir, "train_bpe1000.model") #SentencePiece模型，用于英文分词
            model = load_fireredasr_aed_model(model_path) #加载AED模型 （包含模型结构和权重）
            #分词器的特点：
            # 中文：每个汉字作为一个token
            # 英文：使用SentencePiece进行分词
            # 混合处理：能同时处理中英文混合文本
            tokenizer = ChineseCharEnglishSpmTokenizer(dict_path, spm_model) 
        elif asr_type == "llm":
            model_path = os.path.join(model_dir, "model.pth.tar")
            encoder_path = os.path.join(model_dir, "asr_encoder.pth.tar") #语音编码器权重
            llm_dir = os.path.join(model_dir, "Qwen2-7B-Instruct")
            # 加载适配器参数和配置
            # 设置编码器和LLM路径
            # 创建 FireRedAsrLlm 实例
            # 加载预训练权重
            # 创建基于Qwen2的分词器
            # LlmTokenizerWrapper 分词器的特点：
            # 基于Qwen2-7B-Instruct的分词器
            # 添加了特殊的语音token <speech>
            # 支持中英文混合处理
            model, tokenizer = load_firered_llm_model_and_tokenizer(
                model_path, encoder_path, llm_dir)
        model.eval()
        return cls(asr_type, feat_extractor, model, tokenizer)

    def __init__(self, asr_type, feat_extractor, model, tokenizer):
        self.asr_type = asr_type
        self.feat_extractor = feat_extractor #特征提取器
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def transcribe(self, batch_uttid, batch_wav_input, args={}):
        """
        执行语音识别
        
        参数:
            batch_uttid: 音频ID列表
            batch_wav_input: 音频输入列表，支持以下格式：
                - 文件路径列表: ["/path/to/1.wav", "/path/to/2.wav"]
                - numpy数组列表: [(16000, np_array1), (16000, np_array2)]
            args: 解码参数字典
                - return_timestamps: 是否返回词级时间戳 (默认False)
        """
        #返回特征、长度和持续时间
        feats, lengths, durs = self.feat_extractor(batch_wav_input) #提取特征
        total_dur = sum(durs)
        if args.get("use_gpu", False):
            feats, lengths = feats.cuda(), lengths.cuda()
            self.model.cuda()
        else:
            self.model.cpu()
        
        # 是否需要时间戳
        return_timestamps = args.get("return_timestamps", False)

        if self.asr_type == "aed":
            start_time = time.time()

            hyps = self.model.transcribe( #执行语音识别 编码与解码
                feats, lengths,
                args.get("beam_size", 1),
                args.get("nbest", 1),
                args.get("decode_max_len", 0),
                args.get("softmax_smoothing", 1.0),
                args.get("aed_length_penalty", 0.0),
                args.get("eos_penalty", 1.0),
                return_attention=return_timestamps  # 传递参数
            )
            # 计算RTF（实时因子）
            elapsed = time.time() - start_time
            rtf= elapsed / total_dur if total_dur > 0 else 0
            ### 第4步：后处理与结果格式化
            results = [] #存储识别结果
            for i, (uttid, wav_input, hyp, dur, length) in enumerate(zip(batch_uttid, batch_wav_input, hyps, durs, lengths)):
                hyp = hyp[0]   # 只取1-best结果
                hyp_ids = [int(id) for id in hyp["yseq"].cpu()]
                text = self.tokenizer.detokenize(hyp_ids) #将token ID转换为文本
                
                result = {"uttid": uttid, "text": text, "wav": wav_input, "rtf": f"{rtf:.4f}"}
                
                # 如果需要时间戳
                if return_timestamps and "cross_attention" in hyp:
                    audio_duration_ms = dur * 1000  # 转换为毫秒
                    num_frames = length.item()  # 该音频的帧数
                    
                    # 计算token级时间戳
                    attention_weights = hyp["cross_attention"]  # [num_tokens, num_frames]
                    
                    tokens, timestamps = compute_token_timestamps_from_attention(
                        attention_weights,
                        hyp_ids,
                        self.tokenizer,
                        audio_duration_ms,
                        num_frames
                    )
                    
                    # 格式化文本（用空格分隔）
                    text_with_spaces = format_text_with_spaces(tokens)
                    
                    result['text'] = text_with_spaces
                    result['timestamp'] = timestamps
                    result['tokens'] = tokens
                elif return_timestamps:
                    # 如果没有attention权重，使用线性插值作为备用方案
                    audio_duration_ms = dur * 1000
                    num_frames = length.item()
                    
                    tokens, timestamps = compute_token_timestamps_linear(
                        hyp_ids,
                        self.tokenizer,
                        audio_duration_ms,
                        num_frames
                    )
                    
                    text_with_spaces = format_text_with_spaces(tokens)
                    result['text'] = text_with_spaces
                    result['timestamp'] = timestamps
                    result['tokens'] = tokens
                
                results.append(result)
            
            return results

        elif self.asr_type == "llm":
            # 使用LLM分词器预处理文本输入
            # 为每个样本创建空字符串作为初始输入，用于解码生成
            input_ids, attention_mask, _, _ = \
                LlmTokenizerWrapper.preprocess_texts(
                    origin_texts=[""]*feats.size(0), tokenizer=self.tokenizer,
                    max_len=128, decode=True)
            
            # 如果使用GPU，将输入数据转移到CUDA设备
            if args.get("use_gpu", False):
                input_ids = input_ids.cuda()
                attention_mask = attention_mask.cuda()
            
            # 记录推理开始时间，用于计算实时率（RTF）
            start_time = time.time()

            # 调用模型的转录方法，执行语音识别
            # 参数说明：
            # - feats: 音频特征
            # - lengths: 特征序列长度
            # - input_ids: 输入token ID序列
            # - attention_mask: 注意力掩码
            # - beam_size: 束搜索大小，默认为1（贪婪搜索）
            # - decode_max_len: 解码最大长度限制，0表示不限制
            # - decode_min_len: 解码最小长度限制
            # - repetition_penalty: 重复惩罚因子，>1可减少重复
            # - llm_length_penalty: LLM长度惩罚因子
            # - temperature: 采样温度，控制输出的随机性
            generated_ids = self.model.transcribe(
                feats, lengths, input_ids, attention_mask,
                args.get("beam_size", 1),
                args.get("decode_max_len", 0),
                args.get("decode_min_len", 0),
                args.get("repetition_penalty", 1.0),
                args.get("llm_length_penalty", 0.0),
                args.get("temperature", 1.0)
            )

            # 计算推理耗时和实时率（RTF）
            # RTF = 处理时间 / 音频时长，越小表示处理越快
            elapsed = time.time() - start_time
            rtf= elapsed / total_dur if total_dur > 0 else 0
            
            # 使用分词器将生成的token ID序列解码为文本
            # skip_special_tokens=True 表示跳过特殊标记（如<pad>, <eos>等）
            texts = self.tokenizer.batch_decode(generated_ids,
                                                skip_special_tokens=True)
            # 构建返回结果列表
            results = []
            for i, (uttid, wav_input, text, dur, length) in enumerate(zip(batch_uttid, batch_wav_input, texts, durs, lengths)):
                # 基本结果信息：语音ID、识别文本、音频路径、实时率
                result = {"uttid": uttid, "text": text, "wav": wav_input, "rtf": f"{rtf:.4f}"}
                
                # LLM模式的时间戳生成（采用简单的线性分配策略）
                if return_timestamps:
                    # 将音频时长转换为毫秒
                    audio_duration_ms = dur * 1000
                    
                    # 按字符分割文本（适用于中文识别）
                    # 移除空格后将文本转换为字符列表
                    tokens = list(text.replace(' ', ''))
                    num_tokens = len(tokens)
                    
                    # 如果有识别出的字符，生成时间戳
                    if num_tokens > 0:
                        timestamps = []
                        # 计算每个字符平均占用的时间（简单均分策略）
                        time_per_token = audio_duration_ms / num_tokens
                        
                        # 为每个字符生成开始和结束时间戳
                        for j in range(num_tokens):
                            start_ms = int(j * time_per_token)
                            end_ms = int((j + 1) * time_per_token)
                            timestamps.append([start_ms, end_ms])
                        
                        # 更新结果：用空格分隔的字符、时间戳列表、字符列表
                        result['text'] = ' '.join(tokens)
                        result['timestamp'] = timestamps
                        result['tokens'] = tokens
                
                # 将当前样本的结果添加到结果列表
                results.append(result)
            
            # 返回批量识别结果
            return results



def load_fireredasr_aed_model(model_path):
    package = torch.load(model_path, map_location=lambda storage, loc: storage, weights_only=False)
    print("model args:", package["args"])
    model = FireRedAsrAed.from_args(package["args"])
    model.load_state_dict(package["model_state_dict"], strict=True)
    return model


def load_firered_llm_model_and_tokenizer(model_path, encoder_path, llm_dir):
    """
    加载 FireRedASR-LLM 模型和分词器

    这是LLM模式的核心加载函数，负责组装完整的语音识别系统，包括：
    - 语音编码器（从预训练AED模型中提取）
    - 大语言模型（Qwen2-7B-Instruct）
    - 适配器（连接编码器和LLM）
    - 分词器（处理文本输入输出）

    参数:
        model_path: 适配器权重文件路径 (model.pth.tar)
                   包含：package["args"] - 模型配置参数
                        package["model_state_dict"] - 适配器的预训练权重
        encoder_path: 语音编码器权重文件路径 (asr_encoder.pth.tar)
                     来自预训练的AED模型
        llm_dir: 大语言模型目录路径 (Qwen2-7B-Instruct/)
                包含模型权重和tokenizer配置文件

    返回:
        model: FireRedAsrLlm 实例，包含encoder + adapter + llm
        tokenizer: LlmTokenizerWrapper 实例，用于文本处理

    调用链:
        load_firered_llm_model_and_tokenizer
          └─> FireRedAsrLlm.from_args()  # 构建模型架构
               ├─> load_encoder()  # 加载语音编码器
               ├─> AutoModelForCausalLM.from_pretrained()  # 加载LLM
               ├─> Adapter()  # 创建投影器
               └─> LlmTokenizerWrapper.build_llm_tokenizer()  # 创建分词器
          └─> model.load_state_dict()  # 加载适配器权重
    """
    # 步骤1: 加载适配器的checkpoint文件
    # 包含：模型配置参数(args) 和 适配器的预训练权重(model_state_dict)
    package = torch.load(model_path, map_location=lambda storage, loc: storage, weights_only=False)

    # 步骤2: 更新配置参数，设置编码器和LLM的路径
    # 这些路径会在 FireRedAsrLlm.from_args() 中使用
    package["args"].encoder_path = encoder_path  # 语音编码器路径
    package["args"].llm_dir = llm_dir  # 大语言模型路径
    print("model args:", package["args"])

    # 步骤3: 根据配置参数构建完整的模型架构
    # 这会初始化：encoder(未加载权重) + llm + adapter(未加载权重)
    model = FireRedAsrLlm.from_args(package["args"])

    # 步骤4: 加载适配器的预训练权重
    # strict=False 允许部分加载（因为encoder和llm已经有自己的权重了）
    # 这里主要加载的是 encoder_projector 的权重
    model.load_state_dict(package["model_state_dict"], strict=False)

    # 步骤5: 创建分词器（与LLM配套使用）
    # 会添加特殊的 <speech> token用于标记语音特征插入位置
    tokenizer = LlmTokenizerWrapper.build_llm_tokenizer(llm_dir)

    return model, tokenizer
