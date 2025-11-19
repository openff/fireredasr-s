import torch
import torch.nn as nn


class Adapter(nn.Module):
    """
    语音特征到LLM空间的适配器（投影器）

    功能：
        1. 维度映射：将编码器输出映射到LLM的隐藏层维度
        2. 时序下采样：减少语音特征序列的长度，降低计算量

    架构：
        Linear1: encoder_dim * downsample_rate -> llm_dim
        ReLU激活
        Linear2: llm_dim -> llm_dim

    示例：
        假设 encoder_dim=512, llm_dim=4096, downsample_rate=2
        输入: [batch, 500, 512]
        重塑: [batch, 250, 1024]  (每2帧合并为1帧)
        经过网络: [batch, 250, 4096]
    """

    def __init__(self, encoder_dim, llm_dim, downsample_rate=2):
        """
        初始化适配器

        参数:
            encoder_dim: 编码器输出维度（如512）
            llm_dim: LLM隐藏层维度（如4096）
            downsample_rate: 下采样率（如2，表示每2帧合并为1帧）
        """
        super().__init__()
        self.ds = downsample_rate

        # 第一层线性变换：将下采样后的特征映射到LLM维度
        # 输入维度 = encoder_dim * downsample_rate（因为多帧拼接）
        self.linear1 = nn.Linear(encoder_dim * downsample_rate, llm_dim)
        self.relu = nn.ReLU()

        # 第二层线性变换：进一步处理特征
        self.linear2 = nn.Linear(llm_dim, llm_dim)

    def forward(self, x, x_lens):
        """
        前向传播：下采样 + 维度映射

        参数:
            x: 编码器输出特征 [batch, seq_len, encoder_dim]
               如 [2, 500, 512]
            x_lens: 各样本的有效长度 [batch]
                   如 [500, 480]

        返回:
            x: 投影后的特征 [batch, new_seq_len, llm_dim]
               如 [2, 250, 4096]
            new_x_lens: 下采样后的有效长度 [batch]
                       如 [250, 240]

        处理步骤:
            1. 丢弃不能整除的帧（确保能均匀下采样）
            2. 重塑张量，将连续的downsample_rate帧合并
            3. 通过两层MLP映射到LLM空间
        """
        batch_size, seq_len, feat_dim = x.size()

        # ============================================================
        # 步骤1: 处理序列长度，确保能整除downsample_rate
        # ============================================================
        # 计算需要丢弃的帧数
        # 示例：seq_len=501, ds=2 -> 需要丢弃1帧，使其变为500
        num_frames_to_discard = seq_len % self.ds
        if num_frames_to_discard > 0:
            x = x[:, :-num_frames_to_discard, :]  # 丢弃末尾的帧
        seq_len = x.size(1)  # 更新序列长度

        # ============================================================
        # 步骤2: 时序下采样（通过reshape实现特征拼接）
        # ============================================================
        # 原始形状：[batch, seq_len, feat_dim]  如 [2, 500, 512]
        # 目标：将每downsample_rate帧合并为1帧
        #
        # 重塑为：[batch, seq_len//ds, feat_dim*ds]  如 [2, 250, 1024]
        # 这相当于将 [feat_0, feat_1] 拼接成 [feat_0; feat_1]
        x = x.contiguous()
        x = x.view(
            batch_size, seq_len // self.ds, feat_dim * self.ds
        )

        # ============================================================
        # 步骤3: 通过MLP映射到LLM空间
        # ============================================================
        # Linear1: [batch, 250, 1024] -> [batch, 250, 4096]
        x = self.linear1(x)
        x = self.relu(x)
        # Linear2: [batch, 250, 4096] -> [batch, 250, 4096]
        x = self.linear2(x)

        # ============================================================
        # 步骤4: 更新有效长度
        # ============================================================
        # 确保长度不超过当前序列长度，然后除以下采样率
        # 示例：原始长度 [500, 480] -> 下采样后 [250, 240]
        new_x_lens = torch.clamp(x_lens, max=seq_len) // self.ds

        return x, new_x_lens
