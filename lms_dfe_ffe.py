import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Rs = 1e6                
SPS = 32                
Fs = Rs * SPS           
N_SYM = 20000           

# Complex Channel (2 pole loss + 50->150->50 Ohm 3-UI echo)
Z0 = 50.0
Z_MISMATCH = 150.0
GAMMA = (Z_MISMATCH - Z0) / (Z_MISMATCH + Z0)   # +0.50 -> 25% 1st echo, 6.25% 2nd echo
ECHO_DELAY_UI = 3
D = ECHO_DELAY_UI * SPS

# Real Hardware ADC & Analog Noise (0.00-3.30 V PCB mapped to [-4.125, +4.125])
ADC_BITS = 8
ADC_VMIN = -4.125
ADC_VMAX =  4.125
NOISE_RMS_SIM = 0.025   # 10 mV_rms PCB analog front end thermal noise

# Adaptive LMS Equalizer Settings
N_DFE = 6               # 6 post cursor DFE taps (covers h[+1] through h[+6]!)
N_TRAIN = 2500          # First 2,500 symbols = Training Mode; rest = Blind Decision Directed
MU_FFE = 0.0010         # FFE step size (tunes c_pre & c_main)
MU_DFE = 0.0005         # DFE step size (tunes w1 ... w6)

def generate_prbs15(num_bits):
    state = 0x7FFF
    bits = np.empty(num_bits, dtype=np.int8)
    for i in range(num_bits):
        bits[i] = state & 1
        new_bit = ((state >> 14) ^ (state >> 13)) & 1
        state = ((state << 1) | new_bit) & 0x7FFF
    return bits

def bits_to_pam4(bits):
    lut = np.array([-3.0, -1.0, 3.0, 1.0])  # Gray: 00->-3, 01->-1, 11->+1, 10->+3
    return lut[2 * bits[0::2] + bits[1::2]]

def slice_pam4(v):
    """Snaps a single analog/DSP value to nearest PAM4 level (-3, -1, +1, +3)."""
    if v < -2.0:
        return -3.0
    elif v < 0.0:
        return -1.0
    elif v < 2.0:
        return 1.0
    else:
        return 3.0

def levels_to_bits(levels):
    """Converts an array of PAM4 levels (-3, -1, +1, +3) back to Gray bits."""
    idx = np.digitize(levels, [-2.0, 0.0, 2.0])
    out = np.empty(2 * len(levels), dtype=np.int8)
    out[0::2] = np.array([0, 0, 1, 1], dtype=np.int8)[idx]
    out[1::2] = np.array([0, 1, 1, 0], dtype=np.int8)[idx]
    return out

def quantize_adc(x, bits=ADC_BITS, v_min=ADC_VMIN, v_max=ADC_VMAX):
    """Uniform mid-rise N-bit ADC with hard rail clipping."""
    n_codes = 2 ** bits
    step = (v_max - v_min) / n_codes
    x_clip = np.clip(x, v_min, v_max)
    codes = np.clip(np.floor((x_clip - v_min) / step), 0, n_codes - 1)
    return v_min + (codes + 0.5) * step

# Builds channel + noise + ctle + 8 bit adc
b_rc, a_rc     = signal.bilinear([1.0], [800e-9, 1.0], fs=Fs)
b_hf, a_hf     = signal.bilinear([1.0], [300e-9, 1.0], fs=Fs)
b_ctle, a_ctle = signal.bilinear([800e-9, 1.0], [200e-9, 1.0], fs=Fs)

b_echo = np.array([1.0 - GAMMA**2])
a_echo = np.zeros(D + 1)
a_echo[0] = 1.0
a_echo[D] = -(GAMMA**2)

def run_analog_front_end(wave):
    """Echo Channel followed by Analog CTLE."""
    w = signal.lfilter(b_rc, a_rc, wave)
    w = signal.lfilter(b_hf, a_hf, w)
    w = signal.lfilter(b_echo, a_echo, w)
    return signal.lfilter(b_ctle, a_ctle, w)

# Measure single pulse peak delay & main cursor h[0]
P_START = 4 * SPS
pulse_in = np.zeros(18 * SPS)
pulse_in[P_START : P_START + SPS] = 1.0
pulse_out = run_analog_front_end(pulse_in)
peak_idx = int(np.argmax(pulse_out))
pulse_delay = peak_idx - P_START
h0 = pulse_out[peak_idx]

# Generate PRBS15 PAM4 -> Analog Front-End -> Thermal Noise
tx_bits = generate_prbs15(2 * N_SYM)
tx_syms = bits_to_pam4(tx_bits)
tx_wave = np.repeat(tx_syms, SPS)

rx_analog = run_analog_front_end(tx_wave)

# Sample at baud rate (1 sample per symbol right at main peak, as if CDR is locked)
N_VALID = N_SYM - 10
sym_sample_idx = np.arange(N_VALID) * SPS + pulse_delay
rx_baud = rx_analog[sym_sample_idx]

rng = np.random.default_rng(42)
rx_noisy = rx_baud + rng.normal(0.0, NOISE_RMS_SIM, len(rx_baud))

# Pass through 8 bit ADC
x_adc = quantize_adc(rx_noisy, bits=ADC_BITS)

# Adaptive LMS : 2 tap FFE + 6 tap DFE
START = 20
END = N_VALID - 10
N_RUN = END - START

# Equalizer tap weights (start completely blind: no echo knowledge)
c_pre = 0.0                  # FFE pre-cursor tap (x[n+1])
c_main = 1.0                 # FFE main-cursor / AGC tap (x[n])
w_dfe = np.zeros(N_DFE)      # DFE post-cursor taps: [w1, w2, w3, w4, w5, w6]
d_hist = np.zeros(N_DFE)     # Past 6 clean decisions: [d[n-1], ..., d[n-6]]

# Arrays to record live telemetry for plots & BER
y_eq_hist = np.zeros(N_RUN)
d_hat_hist = np.zeros(N_RUN)
mse_hist = np.zeros(N_RUN)
c_main_hist = np.zeros(N_RUN)
c_pre_hist = np.zeros(N_RUN)
w_hist = np.zeros((N_RUN, N_DFE))

for i in range(N_RUN):
    n = START + i

    # Compute 2 Tap FFE output (fixes pre-cursor + scales gain)
    y_ffe = c_pre * x_adc[n + 1] + c_main * x_adc[n]

    # Subtract 6 Tap DFE echo estimate using past clean decisions
    y_n = y_ffe - np.dot(w_dfe, d_hist)

    # PAM4 Slicer makes a decision
    d_hat = slice_pam4(y_n)

    # Pick target symbol: known PRBS during Training, slicer output in Blind DD mode
    if i < N_TRAIN:
        d_target = tx_syms[n]     # Training Mode
    else:
        d_target = d_hat          # Decision Directed (Blind) Mode

    # Measure Error & Update ALL Taps via LMS
    err = d_target - y_n
    c_pre  += MU_FFE * err * x_adc[n + 1]
    c_main += MU_FFE * err * x_adc[n]
    w_dfe  -= MU_DFE * err * d_hist

    # Shift decision into DFE memory for next symbol
    d_hist[1:] = d_hist[:-1]
    d_hist[0] = d_target

    # Save history
    y_eq_hist[i] = y_n
    d_hat_hist[i] = d_hat
    mse_hist[i] = err ** 2
    c_main_hist[i] = c_main
    c_pre_hist[i] = c_pre
    w_hist[i] = w_dfe

# Evaluate only in Blind Decision Directed Mode (after training ends)
dd_slice = slice(N_TRAIN, N_RUN)
true_dd_bits = tx_bits[2 * (START + N_TRAIN) : 2 * END]

# Baseline BEFORE DSP: ADC output with ideal AGC scaling (x_adc / h0), NO FFE/DFE
before_dd_scaled = x_adc[START + N_TRAIN : END] / h0
bits_before = levels_to_bits(before_dd_scaled)
err_before = int(np.sum(bits_before != true_dd_bits))
ber_before = err_before / len(true_dd_bits)

# AFTER DSP: Adaptive 2 Tap FFE + 6 Tap DFE
bits_after = levels_to_bits(d_hat_hist[dd_slice])
err_after = int(np.sum(bits_after != true_dd_bits))
ber_after = err_after / len(true_dd_bits)

print("=== End to End ADC DSP (FFE + Adaptive LMS DFE) Report ===")
print(f"ADC Resolution / Noise     : {ADC_BITS}-bit ({2**ADC_BITS} codes) | 10.0 mV_rms PCB noise")
print(f"Training -> Blind Handoff  : Symbol {N_TRAIN} (evaluated on {len(true_dd_bits)} blind bits)")
print("\nLearned Tap Weights (Final Values vs. Channel Physics):")
print(f"  FFE c_pre  (pre-cursor)  : {c_pre:+.4f}")
print(f"  FFE c_main (auto AGC)    : {c_main:+.4f}   (expected 1/h[0] = {1.0/h0:+.4f})")
for k in range(N_DFE):
    tag = "  <-- 1st ECHO (expected +0.2500)" if k == 2 else ("  <-- 2nd ECHO (expected +0.0625)" if k == 5 else "")
    print(f"  DFE w[{k+1}]  (post-cursor) : {w_dfe[k]:+.4f}{tag}")

print("\nBit Error Rate (Blind Decision-Directed Mode):")
print(f"  BEFORE DSP (CTLE + 8 bit ADC only) : {err_before:>5d} / {len(true_dd_bits)} bits  (BER = {ber_before:.3e})")
print(f"  AFTER  DSP (FFE + 6 Tap LMS DFE)   : {err_after:>5d} / {len(true_dd_bits)} bits  (BER = {ber_after:.3e})")

fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
N_ZOOM = 4000
x_taps = np.arange(N_ZOOM)

# LMS Tap Weight Convergence
ax = axes[0, 0]
ax.plot(x_taps, c_main_hist[:N_ZOOM], color="#1f77b4", linewidth=1.8, label=f"FFE c_main (AGC -> {c_main:.2f})")
ax.plot(x_taps, w_hist[:N_ZOOM, 2], color="#d62728", linewidth=1.9, label=f"DFE w[3] 1st Echo (-> {w_dfe[2]:.3f})")
ax.plot(x_taps, w_hist[:N_ZOOM, 0], color="#2ca02c", linewidth=1.5, label=f"DFE w[1] RC Tail (-> {w_dfe[0]:.3f})")
ax.plot(x_taps, w_hist[:N_ZOOM, 5], color="#9467bd", linewidth=1.5, label=f"DFE w[6] 2nd Echo (-> {w_dfe[5]:.3f})")
ax.plot(x_taps, c_pre_hist[:N_ZOOM], color="gray", linestyle="--", linewidth=1.2, label=f"FFE c_pre (-> {c_pre:.3f})")
ax.axhline(0.25, color="#d62728", linestyle=":", alpha=0.6)
ax.axvline(N_TRAIN, color="black", linestyle="--", linewidth=1.1, label="Training -> Blind DD")
ax.set_title("1. Adaptive LMS Tap Weight Convergence\n(Receiver Automatically Discovers Channel Echoes!)")
ax.set_xlabel("Symbol Index")
ax.set_ylabel("Tap Weight Value")
ax.set_xlim(0, N_ZOOM)
ax.legend(fontsize=8, loc="right")
ax.grid(True, alpha=0.25)

# MSE Learning Curve (dB)
ax = axes[0, 1]
WIN = 150
mse_smooth = np.convolve(mse_hist, np.ones(WIN) / WIN, mode="valid")
mse_db = 10.0 * np.log10(np.maximum(mse_smooth, 1e-8))
x_mse = np.arange(WIN - 1, N_RUN)
ax.plot(x_mse, mse_db, color="#1f77b4", linewidth=1.5, label="Smoothed Equalizer MSE (dB)")
ax.axvline(N_TRAIN, color="black", linestyle="--", linewidth=1.1, label="Training -> Blind DD")
ax.set_title("2. LMS Learning Curve (Mean Squared Error)\n(Error Plunges ~25+ dB & Stays Locked Blind)")
ax.set_xlabel("Symbol Index")
ax.set_ylabel("MSE (dB)")
ax.set_xlim(0, N_RUN)
ax.set_ylim(-32, 4)
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.25)

# BEFORE DSP: Baud Sampled PAM4 Levels (ADC Output, AGC-Scaled)
N_SCAT = 1500
ax = axes[1, 0]
ax.scatter(np.arange(N_SCAT), before_dd_scaled[:N_SCAT], s=4, alpha=0.5, color="#d62728")
for th in [-2.0, 0.0, 2.0]:
    ax.axhline(th, color="black", linestyle="--", linewidth=0.9, alpha=0.75)
ax.set_title(f"3. BEFORE DSP (CTLE + 8-Bit ADC Only)\nEyes Slammed Shut — BER = {ber_before:.2e}")
ax.set_xlabel("Blind Symbol Index")
ax.set_ylabel("Normalized Level (V)")
ax.set_xlim(0, N_SCAT)
ax.set_ylim(-4.6, 4.6)
ax.grid(True, alpha=0.25)

# AFTER DSP: Equalized PAM4 Levels (FFE + 6 Tap LMS DFE)
ax = axes[1, 1]
ax.scatter(np.arange(N_SCAT), y_eq_hist[N_TRAIN : N_TRAIN + N_SCAT], s=4, alpha=0.5, color="#1f77b4")
for th in [-2.0, 0.0, 2.0]:
    ax.axhline(th, color="black", linestyle="--", linewidth=0.9, alpha=0.75)
ax.set_title(f"4. AFTER DSP (2-Tap FFE + 6-Tap Adaptive LMS DFE)\n4 Razor-Sharp PAM4 Bands — BER = {ber_after:.2e}")
ax.set_xlabel("Blind Symbol Index")
ax.set_ylabel("Equalized Level (V)")
ax.set_xlim(0, N_SCAT)
ax.set_ylim(-4.6, 4.6)
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("lms_dfe_ffe.png", dpi=180)
print("\nSaved plot to lms_dfe_ffe.png")
plt.show()