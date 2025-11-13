#!/bin/bash
# 测试单个音频文件的词级时间戳功能
#conda activate QNMDAI &&  sh /home/jiangbojin/QNMDAI/qnmdai/hdd-AI/QNAAI/fireredasr/test_timestamp_single.sh
# 测试音频
TEST_WAV="/data/8T/modle/audio-text/out6.wav"

# 模型配置
MODEL_TYPE="aed"
MODEL_DIR="/data/8T/modle/FireRedASR-AED-L"

echo "音频文件: $TEST_WAV"
echo "模型类型: $MODEL_TYPE"
echo "模型路径: $MODEL_DIR"
echo ""


echo "=========================================="
echo "测试1: 普通转录（无时间戳）"
echo "=========================================="
python fireredasr/wavASR.py \
    --asr_type $MODEL_TYPE \
    --model_dir $MODEL_DIR \
    --wav_path $TEST_WAV \
    --use_gpu 1

echo ""
echo "=========================================="
echo "测试2: 带时间戳转录（文本格式）"
echo "=========================================="
python fireredasr/wavASR.py \
    --asr_type $MODEL_TYPE \
    --model_dir $MODEL_DIR \
    --wav_path $TEST_WAV \
    --use_gpu 1 \
    --return_timestamps

echo ""
echo "=========================================="
echo "测试3: 带时间戳转录（JSON格式）"
echo "=========================================="
python fireredasr/wavASR.py \
    --asr_type $MODEL_TYPE \
    --model_dir $MODEL_DIR \
    --wav_path $TEST_WAV \
    --use_gpu 1 \
    --return_timestamps 

echo ""
echo "=========================================="
echo "测试4: 保存到文件（JSON格式，含时间戳）"
echo "=========================================="
python fireredasr/wavASR.py \
    --asr_type $MODEL_TYPE \
    --model_dir $MODEL_DIR \
    --wav_path $TEST_WAV \
    --use_gpu 1 \
    --return_timestamps 


echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="

