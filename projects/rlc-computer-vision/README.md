# RLC Computer Vision Lab (Python)

This lab mirrors the MATLAB experiment in
[`engineering-matlab-labs/projects/rlc-computer-vision`](https://github.com/bahmanpouyanmehr-sys/engineering-matlab-labs/tree/main/projects/rlc-computer-vision).

## Objectives

1. Simulate the underdamped natural response of a series RLC circuit.
2. Render the response as a calibrated PNG chart.
3. Recover the red curve using RGB thresholding (a basic computer-vision step).
4. Map image pixels back to seconds and volts, then calculate RMSE against the analytical response.

## Circuit model

The initial conditions are a charged capacitor and zero initial inductor current:

- (R = 20\ \Omega)
- (L = 10\ \mathrm{mH})
- (C = 10\ \mu\mathrm{F})
- (V_C(0) = 5\ \mathrm{V})

For an underdamped series RLC circuit:

`alpha = R / (2L)`, `omega_0 = 1 / sqrt(LC)`, and
`omega_d = sqrt(omega_0^2 - alpha^2)`.

`Vc(t) = V0 exp(-alpha t) [cos(omega_d t) + (alpha/omega_d) sin(omega_d t)]`.

## Setup and run

Python 3.10+ is recommended. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy matplotlib pillow
python rlc_cv_demo.py
```

The script writes:

- `rlc_signal_cv.png`: generated chart image used as the computer-vision input.
- `rlc_cv_comparison.png`: analytical response overlaid with the recovered image trace.

## Interpretation and limitations

The RMSE is the voltage error between detected red pixels and the analytical response at the corresponding pixel-derived times. Rasterization and pixel quantization introduce a small error.

This is a controlled proof of concept, not a general chart reader: the plot bounds, voltage range, and red trace color are known in advance. It uses Pillow for image I/O and pixel access, NumPy for calculations, and Matplotlib for the comparison plot.

**Important:** this first version uses simulated data only. It is not an oscilloscope capture or real ATmega32 ADC measurement. A later hardware stage can replace the simulated signal with calibrated ADC samples transferred over UART. The analog input range, sampling rate, grounding, and input protection must be designed before connecting a physical circuit.
