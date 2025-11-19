import re

import torch
from transformers import AutoTokenizer
from transformers.trainer_pt_utils import LabelSmoother

# 特殊token定义
DEFAULT_SPEECH_TOKEN = "<speech>"  # 语音特征占位符
IGNORE_TOKEN_ID = LabelSmoother.ignore_index  # -100，训练时忽略的标签ID


class LlmTokenizerWrapper:
    """
    LLM分词器封装类

    功能：
        1. 构建基于Qwen2的分词器，并添加特殊语音token
        2. 清理和预处理文本（去除标点、处理空格）
        3. 构造训练/推理用的prompt模板
        4. 处理batch数据的padding和attention mask

    核心方法：
        - build_llm_tokenizer: 创建分词器
        - clean_text: 文本清理
        - preprocess_texts: 构造prompt并tokenize
    """

    @classmethod
    def build_llm_tokenizer(cls, llm_path, use_flash_attn=False):
        """
        构建LLM分词器并添加特殊token

        参数:
            llm_path: LLM模型目录路径（包含tokenizer配置）
            use_flash_attn: 是否使用Flash Attention（影响padding方向）

        返回:
            tokenizer: 增强后的分词器实例

        特殊处理:
            - 添加 <speech> token 用于标记语音特征插入位置
            - Flash Attention模式使用左padding（left padding）
            - 标准模式使用右padding（right padding）
        """
        # 从预训练模型加载分词器
        tokenizer = AutoTokenizer.from_pretrained(llm_path)

        # 设置padding方向
        if use_flash_attn:
            # Flash Attention要求左padding（因果注意力机制）
            tokenizer.padding_side = "left"
        else:
            # 标准模式使用右padding
            tokenizer.padding_side = "right"

        # 添加特殊的语音token
        special_tokens_dict = {"additional_special_tokens": [DEFAULT_SPEECH_TOKEN]}
        tokenizer.add_special_tokens(special_tokens_dict)

        return tokenizer

    @classmethod
    def clean_text(cls, origin_text):
        """
        清理和规范化文本

        功能：
            1. 去除中英文标点符号
            2. 合并多余空格
            3. 去除中文之间的空格，保留英文单词间的空格
            4. 转换为小写

        参数:
            origin_text: 原始文本
                        如 "你好，World！  这是测试。"

        返回:
            text: 清理后的文本
                 如 "你好world这是测试"

        示例:
            输入: "你好，World！  这是 测试。"
            步骤1（去标点）: "你好World  这是 测试"
            步骤2（合并空格）: "你好World 这是 测试"
            步骤3（处理中文空格）: "你好world这是测试"
            步骤4（小写）: "你好world这是测试"
        """
        # ============================================================
        # 步骤1: 去除中英文标点符号
        # ============================================================
        # 包括：，。？！,\.!?《》（）·""、\/
        text = re.sub("[，。？！,\.!?《》（）\·""、\\/]", "", origin_text)

        # ============================================================
        # 步骤2: 合并多个连续空格为一个空格
        # ============================================================
        text = re.sub("\s+", " ", text)

        # ============================================================
        # 步骤3: 处理中英文混合的空格
        # ============================================================
        # 去除中文字符之间的空格，保留英文单词之间的空格
        # Unicode范围：
        #   \u3400-\u4dbf: CJK扩展A
        #   \u4e00-\u9fff: CJK统一汉字
        pattern = re.compile(r'([\u3400-\u4dbf\u4e00-\u9fff])')  # 匹配中文字符
        parts = pattern.split(text.strip())  # 按中文字符分割
        parts = [p for p in parts if len(p.strip()) > 0]  # 去除空字符串
        text = "".join(parts)  # 重新拼接（中文间无空格）
        text = text.strip()

        # ============================================================
        # 步骤4: 转换为小写（仅影响英文）
        # ============================================================
        text = text.lower()

        return text

    @classmethod
    def preprocess_texts(cls, origin_texts, tokenizer, max_len, decode=False):
        """
        预处理文本并构造prompt模板

        功能：
            1. 清理文本
            2. 构造对话格式的prompt
            3. 使用tokenizer进行编码
            4. 生成attention mask和labels

        参数:
            origin_texts: 原始文本列表（训练时是标注文本，推理时可以是空字符串）
                         如 ["你好世界", "测试音频"]
            tokenizer: LLM分词器实例
            max_len: 最大序列长度
            decode: 是否为推理模式
                   - True: 推理模式，assistant部分为空（待生成）
                   - False: 训练模式，assistant部分包含完整标注

        返回:
            input_ids: token ID序列 [batch, seq_len]
            attention_mask: 注意力掩码 [batch, seq_len]
            target_ids: 训练目标（推理时无用）[batch, seq_len]
            clean_texts: 清理后的文本列表

        Prompt模板结构:
            训练模式:
                <|im_start|>user
                <speech>请转写音频为文字<|im_end|>
                <|im_start|>assistant
                你好世界<|im_end|>

            推理模式:
                <|im_start|>user
                <speech>请转写音频为文字<|im_end|>
                <|im_start|>assistant
                (待生成，不添加<|im_end|>)
        """
        messages = []
        clean_texts = []

        # ============================================================
        # 步骤1: 清理文本并构造消息格式
        # ============================================================
        for i, origin_text in enumerate(origin_texts):
            # 清理文本（去标点、规范化）
            text = cls.clean_text(origin_text)
            clean_texts.append(text)

            # 推理模式：assistant内容为空（待LLM生成）
            # 训练模式：assistant内容为清理后的标注文本
            text = text if not decode else ""

            # 构造对话消息（Qwen格式）
            message = [
                # 用户消息：包含<speech> token和转写指令
                {"role": "user", "content": f"{DEFAULT_SPEECH_TOKEN}请转写音频为文字"},
                # 助手回复：训练时包含标注，推理时为空
                {"role": "assistant", "content": text},
            ]
            messages.append(message)

        # ============================================================
        # 步骤2: 应用聊天模板并tokenize
        # ============================================================
        texts = []

        # 根据模式选择模板
        if not decode:
            # 训练模式：完整的对话（包含结束符）
            TEMPLATE = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content']}}{% if loop.last %}{{ '<|im_end|>'}}{% else %}{{ '<|im_end|>\n' }}{% endif %}{% endfor %}"
        else:
            # 推理模式：assistant消息不添加结束符（因为要继续生成）
            TEMPLATE = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content']}}{% if loop.last %}{{''}}{% else %}{{ '<|im_end|>\n' }}{% endif %}{% endfor %}"

        # 应用模板并tokenize
        for i, msg in enumerate(messages):
            print("msg:",msg)
            texts.append(
                tokenizer.apply_chat_template(
                    msg,
                    tokenize=True,  # 直接返回token IDs
                    chat_template=TEMPLATE,
                    add_generation_prompt=False,
                    padding="longest",  # padding到batch中最长序列
                    max_length=max_len,
                    truncation=True,
                )
            )

        # ============================================================
        # 步骤3: Padding处理
        # ============================================================
        # 找到batch中最长的序列
        max_len_texts = max([len(text) for text in texts])

        # 根据padding方向进行padding
        if tokenizer.padding_side == "right":
            # 右padding：在序列末尾添加pad token
            texts = [
                text + [tokenizer.pad_token_id] * (max_len_texts - len(text))
                for text in texts
            ]
        else:
            # 左padding：在序列开头添加pad token
            texts = [
                [tokenizer.pad_token_id] * (max_len_texts - len(text)) + text
                for text in texts
            ]

        # 转换为tensor
        input_ids = torch.tensor(texts, dtype=torch.int)

        # ============================================================
        # 步骤4: 生成训练标签 (target_ids)
        # ============================================================
        # 复制input_ids作为标签
        target_ids = input_ids.clone()
        # 将padding位置的标签设为IGNORE_TOKEN_ID (-100)
        # 这样在计算loss时会被忽略
        target_ids[target_ids == tokenizer.pad_token_id] = IGNORE_TOKEN_ID

        # ============================================================
        # 步骤5: 屏蔽prompt部分的标签（只计算assistant回复的loss）
        # ============================================================
        # 训练时，我们只希望计算assistant生成部分的loss
        # 用户消息和特殊token的loss应该被忽略
        mask_prompt = True
        if mask_prompt:
            # 找到所有 "assistant" token的位置
            mask_indices = torch.where(
                input_ids == tokenizer.convert_tokens_to_ids("assistant")
            )
            # 对每个样本，将assistant token之前的所有位置标记为IGNORE
            for i in range(mask_indices[0].size(0)):
                row = mask_indices[0][i]  # batch索引
                col = mask_indices[1][i]  # 序列位置
                # 屏蔽从开头到assistant token后2个位置
                # +2是为了跳过 "assistant" token 和换行符
                target_ids[row, : col + 2] = IGNORE_TOKEN_ID

        # ============================================================
        # 步骤6: 生成attention mask
        # ============================================================
        # attention_mask: 1表示有效token，0表示padding
        attention_mask = input_ids.ne(tokenizer.pad_token_id)

        # ============================================================
        # 步骤7: 类型转换并返回
        # ============================================================
        target_ids = target_ids.type(torch.LongTensor)
        input_ids = input_ids.type(torch.LongTensor)

        return input_ids, attention_mask, target_ids, clean_texts
