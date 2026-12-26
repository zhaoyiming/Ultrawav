<h1 align="center">Ultrawav</h1>

<p align="center"><strong>Ultrasonic modulation and received signal analysis</strong></p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">简体中文</a> &nbsp; &nbsp; <a href="ultrawav.mlx">Main MATLAB notebook</a> &nbsp;·&nbsp; <a href="send/">Signal examples</a> &nbsp;·&nbsp; <a href="audio/">Recordings</a> &nbsp;·&nbsp; <a href="receive_data/">Python receiver</a></p>

[![Eight spectral peaks of the archived transmit signal](docs/spectrum.svg)](send/multi8a.txt)

<p align="center"><em>Spectrum of the recorded transmit sequence in multi8a.txt at 48 kHz.</em></p>

## Explore an existing recording

Open [ultrawav.mlx](ultrawav.mlx) in MATLAB Live Editor. Change the two `paper/google2/` paths to [audio/google2/](audio/google2/) and add [interface/](interface/) to your MATLAB path before running individual sections. Use [analysis_single.mlx](analysis_single.mlx) to inspect a single example and [analysis_tifs.mlx](analysis_tifs.mlx) for the companion analysis.

| Stage | Entry points |
| --- | --- |
| Encode and decode identifiers | [modulateIP/](modulateIP/) |
| Prepare transmit signals | [send.mlx](send/send.mlx) |
| Collect recordings | [receive_data/](receive_data/) |
| Extract features | [IQ](interface/getIQ.mlx) · [Power](interface/getpower.mlx) · [Profile](interface/getprofile.mlx) |
| Batch processing | [save_tool/](save_tool/) · [tool/](tool/) |

## Reproduce the spectrum

Run this MATLAB example from the project root. The 4,800 samples span 100 ms at 48 kHz. The eight largest peaks run from 17.3 to 22.2 kHz, spaced 700 Hz apart. Magnitude is normalized to the largest peak.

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
