<h1 align="center">Ultrawav</h1>

<p align="center"><strong>超声信号调制与接收分析</strong></p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong> &nbsp; &nbsp; <a href="ultrawav.mlx">MATLAB 主程序</a> &nbsp;·&nbsp; <a href="send/">信号示例</a> &nbsp;·&nbsp; <a href="audio/">录音样例</a> &nbsp;·&nbsp; <a href="receive_data/">Python 接收端</a></p>

[![归档发送信号的八个频谱峰值](docs/spectrum.svg)](send/multi8a.txt)

<p align="center"><em>仓库内 multi8a.txt 发送序列的频谱，采样率为 48 kHz。</em></p>

## 从现有录音开始

在 MATLAB 实时编辑器中打开 [ultrawav.mlx](ultrawav.mlx)，将两处 `paper/google2/` 改为 [audio/google2/](audio/google2/)，把 [interface/](interface/) 加入 MATLAB 搜索路径后再分节运行。可从 [analysis_single.mlx](analysis_single.mlx) 查看单个样例，另见 [analysis_tifs.mlx](analysis_tifs.mlx)。

| 阶段 | 入口 |
| --- | --- |
| 标识编码与解码 | [modulateIP/](modulateIP/) |
| 准备发送信号 | [send.mlx](send/send.mlx) |
| 接收录音 | [receive_data/](receive_data/) |
| 提取特征 | [IQ](interface/getIQ.mlx) · [Power](interface/getpower.mlx) · [Profile](interface/getprofile.mlx) |
| 批量处理 | [save_tool/](save_tool/) · [tool/](tool/) |

## 复现频谱图

在仓库根目录运行以下 MATLAB 示例。采样率为 48 kHz，4,800 个采样点对应 100 毫秒。八个主要峰值位于 17.3 至 22.2 kHz，间隔 700 Hz。幅度按最高峰归一化。

```matlab
x = readmatrix('send/multi8a.txt');
fs = 48000;
x = x(:);
a = abs(fft(x));
f = (0:numel(x)-1) * fs / numel(x);
plot(f / 1000, a / max(a))
xlim([16.8 22.7])
xlabel('Frequency (kHz)')
ylabel('Normalized magnitude')
```
