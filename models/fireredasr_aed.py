import torch

from .module.conformer_encoder import ConformerEncoder
from .module.transformer_decoder import TransformerDecoder


class FireRedAsrAed(torch.nn.Module):
    @classmethod
    def from_args(cls, args):
        return cls(args)

    def __init__(self, args):
        super().__init__()
        self.sos_id = args.sos_id
        self.eos_id = args.eos_id

        self.encoder = ConformerEncoder(
            args.idim, args.n_layers_enc, args.n_head, args.d_model,
            args.residual_dropout, args.dropout_rate,
            args.kernel_size, args.pe_maxlen)

        self.decoder = TransformerDecoder(
            args.sos_id, args.eos_id, args.pad_id, args.odim,
            args.n_layers_dec, args.n_head, args.d_model,
            args.residual_dropout, args.pe_maxlen)

    def transcribe(self, padded_input, input_lengths,
                   beam_size=1, nbest=1, decode_max_len=0,
                   softmax_smoothing=1.0, length_penalty=0.0, eos_penalty=1.0,
                   return_attention=False):
        # - Conformer编码器将音频特征编码为高级表示
        # - 输出编码器输出和掩码（用于后续解码）
        enc_outputs, _, enc_mask = self.encoder(padded_input, input_lengths)
        # 使用Transformer解码器执行批量束搜索
        # 输入：输入参数：
        #   - enc_outputs: [N, Ti, H] - 编码器输出的特征序列
        #   - enc_mask: [N, 1, Ti] - 源序列mask，标记哪些是padding
        #   - beam_size: 束搜索宽度（同时保留多少个候选）
        #   - nbest: 返回前N个最佳假设
        #   - decode_max_len: 最大解码长度
        #   - softmax_smoothing: 温度参数（>1软化分布，<1锐化分布）
        #   - length_penalty: GNMT风格的长度惩罚
        #   - eos_penalty: EOS token的惩罚系数
        # 输出：N个最佳识别结果
        nbest_hyps = self.decoder.batch_beam_search(
            enc_outputs, enc_mask,   # 交叉注意力的键和值
            beam_size, nbest, decode_max_len,
            softmax_smoothing, length_penalty, eos_penalty,
            return_attention=return_attention)
        return nbest_hyps
