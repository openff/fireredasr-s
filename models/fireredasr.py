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
            model_path = os.path.join(model_dir, "model.pth.tar")
            dict_path =os.path.join(model_dir, "dict.txt")
            spm_model = os.path.join(model_dir, "train_bpe1000.model")
            model = load_fireredasr_aed_model(model_path)
            tokenizer = ChineseCharEnglishSpmTokenizer(dict_path, spm_model)
        elif asr_type == "llm":
            model_path = os.path.join(model_dir, "model.pth.tar")
            encoder_path = os.path.join(model_dir, "asr_encoder.pth.tar")
            llm_dir = os.path.join(model_dir, "Qwen2-7B-Instruct")
            model, tokenizer = load_firered_llm_model_and_tokenizer(
                model_path, encoder_path, llm_dir)
        model.eval()
        return cls(asr_type, feat_extractor, model, tokenizer)

    def __init__(self, asr_type, feat_extractor, model, tokenizer):
        self.asr_type = asr_type
        self.feat_extractor = feat_extractor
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
        feats, lengths, durs = self.feat_extractor(batch_wav_input)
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

            hyps = self.model.transcribe(
                feats, lengths,
                args.get("beam_size", 1),
                args.get("nbest", 1),
                args.get("decode_max_len", 0),
                args.get("softmax_smoothing", 1.0),
                args.get("aed_length_penalty", 0.0),
                args.get("eos_penalty", 1.0),
                return_attention=return_timestamps  # 传递参数
            )

            elapsed = time.time() - start_time
            rtf= elapsed / total_dur if total_dur > 0 else 0

            results = []
            for i, (uttid, wav_input, hyp, dur, length) in enumerate(zip(batch_uttid, batch_wav_input, hyps, durs, lengths)):
                hyp = hyp[0]  # only return 1-best
                hyp_ids = [int(id) for id in hyp["yseq"].cpu()]
                text = self.tokenizer.detokenize(hyp_ids)
                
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
            input_ids, attention_mask, _, _ = \
                LlmTokenizerWrapper.preprocess_texts(
                    origin_texts=[""]*feats.size(0), tokenizer=self.tokenizer,
                    max_len=128, decode=True)
            if args.get("use_gpu", False):
                input_ids = input_ids.cuda()
                attention_mask = attention_mask.cuda()
            start_time = time.time()

            generated_ids = self.model.transcribe(
                feats, lengths, input_ids, attention_mask,
                args.get("beam_size", 1),
                args.get("decode_max_len", 0),
                args.get("decode_min_len", 0),
                args.get("repetition_penalty", 1.0),
                args.get("llm_length_penalty", 0.0),
                args.get("temperature", 1.0)
            )

            elapsed = time.time() - start_time
            rtf= elapsed / total_dur if total_dur > 0 else 0
            texts = self.tokenizer.batch_decode(generated_ids,
                                                skip_special_tokens=True)
            results = []
            for i, (uttid, wav_input, text, dur, length) in enumerate(zip(batch_uttid, batch_wav_input, texts, durs, lengths)):
                result = {"uttid": uttid, "text": text, "wav": wav_input, "rtf": f"{rtf:.4f}"}
                
                # LLM模式的时间戳（简单线性分配）
                if return_timestamps:
                    audio_duration_ms = dur * 1000
                    
                    # 简单按字符分割（中文）
                    tokens = list(text.replace(' ', ''))
                    num_tokens = len(tokens)
                    
                    if num_tokens > 0:
                        timestamps = []
                        time_per_token = audio_duration_ms / num_tokens
                        for j in range(num_tokens):
                            start_ms = int(j * time_per_token)
                            end_ms = int((j + 1) * time_per_token)
                            timestamps.append([start_ms, end_ms])
                        
                        result['text'] = ' '.join(tokens)
                        result['timestamp'] = timestamps
                        result['tokens'] = tokens
                
                results.append(result)
            
            return results



def load_fireredasr_aed_model(model_path):
    package = torch.load(model_path, map_location=lambda storage, loc: storage, weights_only=False)
    print("model args:", package["args"])
    model = FireRedAsrAed.from_args(package["args"])
    model.load_state_dict(package["model_state_dict"], strict=True)
    return model


def load_firered_llm_model_and_tokenizer(model_path, encoder_path, llm_dir):
    package = torch.load(model_path, map_location=lambda storage, loc: storage, weights_only=False)
    package["args"].encoder_path = encoder_path
    package["args"].llm_dir = llm_dir
    print("model args:", package["args"])
    model = FireRedAsrLlm.from_args(package["args"])
    model.load_state_dict(package["model_state_dict"], strict=False)
    tokenizer = LlmTokenizerWrapper.build_llm_tokenizer(llm_dir)
    return model, tokenizer
