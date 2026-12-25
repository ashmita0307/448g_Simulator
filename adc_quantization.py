import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Rs = 1e6                
SPS = 32                
Fs = Rs * SPS           
N_SYM = 4000           

# Exact linear link between Python [-4.125, +4.125] and custom PCB [0.00, 3.30 V]:
#   V_pcb = 1.65 + 0.40 * V_sim
#   Sim {-3, -1, +1, +3}  <-->  PCB {0.45, 1.25, 2.05, 2.85 V} (0.80 V gap, 0.45 V headroom)
#   Sim {-4.125, +4.125}  <-->  PCB {0.00, 3.30 V} ADC supply rails
ADC_VMIN = -4.125
ADC_VMAX =  4.125
HW_SCALE = 0.40         # 1.0 sim V = 0.40 V (400 mV) on real PCB
HW_MID   = 1.65         # Mid rail DC bias (V)

# Realistic analog front end thermal noise: 10 mV_rms on PCB (= 0.025 sim V)
NOISE_RMS_SIM = 0.025

def to_pcb_v(v_sim):
    return HW_MID + HW_SCALE * v_sim

def generate_prbs15(num_bits):
    state = 0x7FFF
    bits = np.empty(num_bits, dtype=np.int8)
    for i in range(num_bits):
        bits[i] = state & 1
        new_bit = ((state >> 14) ^ (state >> 13)) & 1
        state = ((state << 1) | new_bit) & 0x7FFF
    return bits

def bits_to_pam4(bits):
    lut = np.array([-3.0, -1.0, 3.0, 1.0])  
    return lut[2 * bits[0::2] + bits[1::2]]

def quantize_adc(x, bits, v_min=ADC_VMIN, v_max=ADC_VMAX):
    """Uniform mid-rise N-bit ADC with hard rail clipping."""
    n_codes = 2 ** bits
    step = (v_max - v_min) / n_codes
    x_clip = np.clip(x, v_min, v_max)
    codes = np.floor((x_clip - v_min) / step)
    codes = np.clip(codes, 0, n_codes - 1)
    return v_min + (codes + 0.5) * step

def calc_snr_db(clean, distorted):
    sig_pow = np.mean(clean ** 2)
    err_pow = np.mean((distorted - clean) ** 2)
    return 10.0 * np.log10(sig_pow / np.maximum(err_pow, 1e-12))

# Using Stage 4 CTLE equalized eye so we isolate ADC quantization & clipping cleanly
tx_bits = generate_prbs15(2 * N_SYM)
tx_syms = bits_to_pam4(tx_bits)
tx_wave = np.repeat(tx_syms, SPS)

b_ch, a_ch = signal.bilinear([1.0], [800e-9, 1.0], fs=Fs)
b_ctle, a_ctle = signal.bilinear([800e-9, 1.0], [200e-9, 1.0], fs=Fs)
rx_clean = signal.lfilter(b_ctle, a_ctle, signal.lfilter(b_ch, a_ch, tx_wave))

# Center transitions neatly so eye sits at 0.50 UI
rx_clean = np.roll(rx_clean, -int(round(0.125 * SPS)))

GUARD = 20
s0, s1 = GUARD * SPS, (N_SYM - GUARD) * SPS
rx_seg = rx_clean[s0:s1]

rng = np.random.default_rng(42)
noise_seg = rng.normal(0.0, NOISE_RMS_SIM, len(rx_seg))
rx_noisy = rx_seg + noise_seg

bits_list = np.array([3, 4, 5, 6, 7, 8, 10])
sqnr_only = np.zeros(len(bits_list))
sndr_real = np.zeros(len(bits_list))
enob_real = np.zeros(len(bits_list))

print("=== ADC Quantization Report (0.00-3.30 V PCB Rails) ===")
print(f"Signal Swing: 0.45-2.85 V (72.7% FS, 800 mV gap) | Analog Noise: {NOISE_RMS_SIM*HW_SCALE*1e3:.1f} mV_rms\n")
print(f"{'Bits':>4} | {'Codes':>5} | {'Step (mV)':>9} | {'Steps/Gap':>9} | {'SQNR(q)':>8} | {'SNDR(+n)':>8} | {'ENOB':>5}")
print("-" * 64)

for i, b in enumerate(bits_list):
    q_only = quantize_adc(rx_seg, b)
    q_noisy = quantize_adc(rx_noisy, b)
    sqnr_only[i] = calc_snr_db(rx_seg, q_only)
    sndr_real[i] = calc_snr_db(rx_seg, q_noisy)
    enob_real[i] = (sndr_real[i] - 1.76) / 6.02

    step_mv = 3300.0 / (2 ** b)
    steps_per_gap = 800.0 / step_mv
    print(f"{b:>4} | {2**b:>5} | {step_mv:>9.2f} | {steps_per_gap:>9.1f} | {sqnr_only[i]:>7.1f}dB | {sndr_real[i]:>7.1f}dB | {enob_real[i]:>5.2f}")

# Ideal noise only ceiling (infinite bit ADC)
snr_noise_ceiling = calc_snr_db(rx_seg, rx_noisy)
print(f"\nInfinite-Bit Ceiling (limited by 10 mV noise): {snr_noise_ceiling:.1f} dB")

gains = np.linspace(0.10, 1.60, 120)
pct_fs = gains * (6.0 / (ADC_VMAX - ADC_VMIN)) * 100.0   # gain=1.0 -> 72.7% FS
sndr_clip = np.zeros(len(gains))

for i, g in enumerate(gains):
    sig_g = g * rx_seg
    q_g = quantize_adc(sig_g + noise_seg, 8)  # Fixed 10 mV PCB noise floor
    sndr_clip[i] = calc_snr_db(sig_g, q_g)

# Precompute 3-bit and 8-bit signals for plots
q3_pcb = to_pcb_v(quantize_adc(rx_noisy, 3))
q8_pcb = to_pcb_v(quantize_adc(rx_noisy, 8))
clean_pcb = to_pcb_v(rx_seg)

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

# Zoomed Waveform: Ideal vs 3-bit vs 8-bit (PCB Volts)
ax = axes[0, 0]
n_zoom = 8 * SPS
t_zoom = np.arange(n_zoom) / SPS
ax.plot(t_zoom, clean_pcb[:n_zoom], color="black", linewidth=1.4, label="Ideal Analog Wave")
ax.step(t_zoom, q3_pcb[:n_zoom], where="post", color="#d62728", linewidth=1.5, alpha=0.85, label="3-bit ADC (412 mV step)")
ax.plot(t_zoom, q8_pcb[:n_zoom], color="#1f77b4", linewidth=1.1, linestyle="--", label="8-bit ADC (12.9 mV step)")
ax.set_title("1. Analog vs. Quantized PAM4 Waveform\n(3-Bit Staircase vs. Crisp 8-Bit)")
ax.set_xlabel("Time (UI)")
ax.set_ylabel("PCB Voltage (V)")
ax.set_xlim(0, 8.0)
ax.set_ylim(-0.05, 3.35)
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.25)

# SQNR & SNDR vs Bit Depth
ax = axes[0, 1]
sine_ref = 6.02 * bits_list + 1.76
ax.plot(bits_list, sine_ref, "--", color="gray", linewidth=1.2, label="Full-Scale Sine (6.02N + 1.76)")
ax.plot(bits_list, sqnr_only, "o-", color="#1f77b4", linewidth=1.6, label="PAM4 Quantization Only (SQNR)")
ax.plot(bits_list, sndr_real, "s-", color="#d62728", linewidth=1.8, label="PAM4 + 10 mV Noise (Real SNDR)")
ax.axhline(snr_noise_ceiling, color="green", linestyle=":", linewidth=1.2, label=f"∞-Bit Noise Ceiling ({snr_noise_ceiling:.1f} dB)")
ax.axvline(8, color="#2ca02c", linestyle="--", alpha=0.55)
ax.set_title("2. SQNR & SNDR vs. ADC Resolution\n(8-Bit Hits the Analog Noise Floor)")
ax.set_xlabel("ADC Resolution (Bits)")
ax.set_ylabel("SQNR / SNDR (dB)")
ax.set_xticks(bits_list)
ax.set_ylim(10, 68)
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, alpha=0.25)

# 8 bit Dynamic Range & Hard Clipping Cliff
ax = axes[1, 0]
ax.plot(pct_fs, sndr_clip, color="#9467bd", linewidth=2.0, label="8-bit SNDR (+10 mV Noise)")
ax.axvline(72.7, color="green", linestyle="--", linewidth=1.3, label="Planned 0.45-2.85 V (72.7% FS)")
ax.axvline(100.0, color="#d62728", linestyle="--", linewidth=1.3, label="0-3.30 V Rail Limit (100% FS)")
ax.set_title("3. 8-Bit Dynamic Range & Clipping Cliff\n(Headroom Keeps Signal Safely Left of Crash)")
ax.set_xlabel("PAM4 Signal Swing (% of 3.3 V ADC Full Scale)")
ax.set_ylabel("SNDR (dB)")
ax.set_xlim(5, 118)
ax.set_ylim(10, 45)
ax.legend(fontsize=8, loc="lower center")
ax.grid(True, alpha=0.25)

# 3 bit Post ADC PAM4 Eye (Discrete Rungs)
ax = axes[1, 1]
t_eye = np.arange(2 * SPS) / SPS
for i in range(0, 300):
    ax.plot(t_eye, q3_pcb[i * SPS : (i + 2) * SPS], color="#d62728", alpha=0.16, linewidth=0.8)
for lvl_v in [0.85, 1.65, 2.45]:
    ax.axhline(lvl_v, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
ax.set_title("4. 3-Bit Quantized PAM4 Eye (Only 8 Rungs!)\n(Too Coarse for Adaptive LMS / DFE)")
ax.set_xlabel("Time (UI)")
ax.set_ylabel("PCB Voltage (V)")
ax.set_xlim(0, 2.0)
ax.set_ylim(-0.05, 3.35)
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("adc_quantization.png", dpi=180)
print("\nSaved plot to adc_quantization.png")
plt.show()