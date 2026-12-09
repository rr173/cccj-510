# FLAC 样本区间消音接口（FLAC sample-interval redaction）

本目录在 Mutagen 源码树中新增了一个**纯 Python 标准库**实现的 FLAC 消音
接口，用于事故录音外部复核场景：把指定的、按样本编号（从 0 开始、
`[start, end)` 半开区间）给出的片段在**所有声道**上置零，其余样本逐
样本保真，并交付一份参数（采样率 / 声道数 / 总样本数）完全一致的标准
FLAC 副本。原始录音不会被修改。

## 入口

推荐的主接口（三种导入路径等价）：

```python
from flac_redaction import mute_sample_intervals
# 或
from mutagen.flac_redaction import mute_sample_intervals
# 或
from mutagen.flac import mute_sample_intervals

result = mute_sample_intervals(
    source="recording.flac",          # 本地原生 FLAC（16-bit 单/双声道）
    target="recording-redacted.flac", # 交付副本路径
    intervals=[(12_345, 13_000), (20_000, 20_4096)],  # [start, end)
)
print(result.sample_rate, result.channels, result.total_samples,
      result.frames_verified, result.md5)
```

也可以使用 Mutagen 的 `FLAC` 对象方法：

```python
import mutagen.flac
audio = mutagen.flac.FLAC("recording.flac")   # 元数据完整时照常显示时长
audio.mute_intervals("redacted.flac", [(12345, 13000)])
```

其他等价名称：`redact_flac`、`redact`、`mute_flac`、
`silence_sample_intervals`、`apply_mute_intervals`、`mute_ranges`；
无状态门面 `FlacRedactor().mute(...) / .redact(...)`；诊断函数
`analyze_flac(path)`。区间也可用关键字 `ranges=` / `mute_ranges=` 传入；
区间可相交、相接，可落在同一帧内部。

命令行：

```bash
python3 flac_redaction.py recording.flac out.flac \
    --interval 12345:13000 --interval 20000:204096 [--json]
python3 -m mutagen.flac_redaction recording.flac out.flac -i 100:200
```

CLI 退出码：`0` 成功；`3` 因存在不可核验且需要保留的样本而拒绝发布；
`1` 其他 FLAC/发布错误；`2` 参数/用法错误。

## 核验与发布语义（与需求逐条对应）

1. **完整帧级核验**：自行解析 FLAC 帧，校验帧头 CRC-8 与整帧 CRC-16，
   并完整解码 CONSTANT / VERBATIM / FIXED(0–4) / LPC(1–32) 子帧与
   4/5-bit 分区 Rice 残差（含 escape、wasted bits），支持独立单/双声道
   以及 left/side、right/side、mid/side 立体声去相关。解码结果曾与
   libsndfile/libFLAC 对真实编码文件逐样本比对一致。
2. **坏区规则**：帧校验错误、非法/保留子帧、末尾截断等都会使该帧覆盖
   的样本成为“不可核验样本”。扫描器在任何帧失败后按字节逐位重新同步，
   只接受能通过 CRC 与完整解码的帧；坏区中的伪同步标记不会让后续正常
   音频丢失或错位——正常帧的样本位置以其帧头样本号/帧号映射为准。
3. **可交付条件**：若全部不可核验样本都落在消音区间内，仍交付完整时长
   副本（这些位置本就置零）；输出 PCM 长度严格等于 STREAMINFO 声明的
   非零总样本数，采样率、声道数一致；输出为仅含 VERBATIM 子帧的标准
   FLAC（带正确 CRC 与 STREAMINFO MD5），并原样保留源文件的元数据块
   （Vorbis 注释、封面等；若源带 ID3v2 前缀则输出为干净的 `fLaC` 流）。
4. **拒绝发布**：只要有需要保留的样本不可核验，抛出
   `flac_redaction.UnverifiableSamplesError`（亦以
   `FlacVerificationError` / `UnverifiableAudioError` /
   `CorruptFrameError` 别名导出）。异常携带：
   - `sample_ranges` / `.sample_intervals`：不能保留的样本区间
     （不可核验区间减去消音覆盖后的并集，半开）；
   - `byte_ranges` / `.byte_intervals`：受影响的文件字节区间（半开），
     `.byte_positions` / `.byte_offsets` / `.offsets` 给出起始字节位置；
   - `details`：每个坏帧/重同步事件的偏移、原因、声明样本范围；
   - 异常消息文本同时包含中文说明与 ASCII 形式的区间/偏移。
5. **目标原子性**：所有解析、核验、解码、编码都在内存中完成；只有成功
   后才在目标同目录创建临时文件、写完 fsync 并 `os.replace` 原子替换。
   因此失败时：已存在的目标内容逐字节不变；原先不存在的目标不会出现；
   临时文件会被清理。
6. **进程复用**：模块与调用均无跨录音的可变状态，同一进程可连续发布
   多份录音（已由测试覆盖）。

## 测试

- `tests/test_flac_redaction.py`：纯标准库 `unittest`，自带微型 FLAC
  写入器构造单/双声道夹具，覆盖逐样本保真、重叠/相接/帧内区间、CRC 坏
  帧、非法子帧（重算 CRC）、末尾截断、伪同步重同步、拒绝时的异常字段
  与目标原子性、同进程复用、参数校验、CLI。运行：

  ```bash
  python3 -m unittest tests.test_flac_redaction -v
  # 或
  pytest tests/test_flac_redaction.py
  ```

- 开发期间另用 numpy + soundfile（捆绑 libsndfile）对真实 LPC/Fixed/
  mid-side FLAC 做过独立参照的逐样本比对与跨采样率（8k–48k）回归。

## 主要文件

| 文件 | 作用 |
| --- | --- |
| `flac_redaction.py` | 规范实现（纯标准库）与 CLI |
| `flac_redact.py` / `redact_flac.py` / `flac_mute.py` | 顶层别名入口 |
| `mutagen/flac_redaction.py` | `mutagen.flac_redaction` 入口（加载上面的实现） |
| `mutagen/flac_redact.py` | 短名别名 |
| `mutagen/flac.py` | 末尾追加 `mute_sample_intervals` 等再导出与 `FLAC.mute_intervals` 方法 |
| `tests/test_flac_redaction.py` | 契约测试 |
