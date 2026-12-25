import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Rs = 1e6                # 1 Msymbol/s (2 Mbps PAM4), 1 UI = 1 us
SPS = 32                # Samples per symbol
Fs = Rs * SPS           # 32 MHz sample rate
N_SYM = 6000            # 6,000 PAM4 symbols = 12,000 bits

# Impedance mismatch segment: 50 Ohm -> 150 Ohm (bad connector/stub) -> 50 Ohm
Z0 = 50.0               # Nominal trace impedance (Ohms)
Z_MISMATCH = 150.0      # Exaggerated mismatch so the echo is unmistakable
ECHO_DELAY_UI = 3       # Round-trip bounce delay = 3 UI (3 us)

GAMMA = (Z_MISMATCH - Z0) / (Z_MISMATCH + Z0)   # +0.50 reflection coefficient
D = ECHO_DELAY_UI * SPS                         # 96 samples

b_rc, a_rc = signal.bilinear([1.0], [800e-9, 1.0], fs=Fs)

# Extra high-frequency pole (mimics steeper skin-effect + dielectric roll-off)
b_hf, a_hf = signal.bilinear([1.0], [300e-9, 1.0], fs=Fs)

# Exact Fabry Perot transmission-line bounce filter:
#   H_echo(z) = (1 - GAMMA^2) / (1 - GAMMA^2 * z^-D)
# Forward pulse passes at (1 - GAMMA^2), 1st ghost echo at +D with GAMMA^2, etc.
b_echo = np.array([1.0 - GAMMA**2])
a_echo = np.zeros(D + 1)
a_echo[0] = 1.0
a_echo[D] = -(GAMMA**2)

# Exact Stage 4 analog CTLE: zero at 800 ns (cancels RC), pole at 200 ns
b_ctle, a_ctle = signal.bilinear([800e-9, 1.0], [200e-9, 1.0], fs=Fs)

def apply_stage6_channel(x):
    """Smooth 2-pole loss + 3-UI impedance-mismatch echo."""
    return signal.lfilter(b_echo, a_echo, signal.lfilter(b_hf, a_hf, signal.lfilter(b_rc, a_rc, x)))

# S parameters
freqs = np.linspace(1e3, 1.5e6, 2000)   # 1 kHz to 1.5 MHz (3x Nyquist)
_, H_rc   = signal.freqz(b_rc, a_rc, worN=freqs, fs=Fs)
_, H_hf   = signal.freqz(b_hf, a_hf, worN=freqs, fs=Fs)
_, H_echo = signal.freqz(b_echo, a_echo, worN=freqs, fs=Fs)
_, H_ctle = signal.freqz(b_ctle, a_ctle, worN=freqs, fs=Fs)

S21_rc       = H_rc
S21_stage6   = H_rc * H_hf * H_echo
S21_with_ctle = S21_stage6 * H_ctle

# Exact input reflection S11 looking into the 50 -> 150 -> 50 Ohm mismatch segment
T_rt = ECHO_DELAY_UI / Rs
z_rt = np.exp(-1j * 2 * np.pi * freqs * T_rt)
S11_refl = (GAMMA - GAMMA * z_rt) / (1.0 - (GAMMA**2) * z_rt)

def to_db(H):
    return 20.0 * np.log10(np.maximum(np.abs(H), 1e-6))

P_START = 4 * SPS
pulse_in = np.zeros(18 * SPS)
pulse_in[P_START : P_START + SPS] = 1.0  # Single lonely 1 UI, 1.0 V pulse

pulse_raw  = apply_stage6_channel(pulse_in)
pulse_ctle = signal.lfilter(b_ctle, a_ctle, pulse_raw)

# Find the true main cursor peak index after CTLE
peak_idx = int(np.argmax(pulse_ctle))
pulse_delay = peak_idx - P_START  # Samples from pulse start to main peak

cursor_ks = np.arange(-2, 9)
cursor_vals = np.array([pulse_ctle[peak_idx + k * SPS] for k in cursor_ks])
h0 = cursor_vals[cursor_ks == 0][0]

# Print S parameter & Pulse Cursor summary
nyq_idx = int(np.argmin(np.abs(freqs - 0.5e6)))
worst_s11_db = np.max(to_db(S11_refl))
worst_isi_v = 3.0 * np.sum(np.abs(cursor_vals[cursor_ks != 0]))

print("=== Complex Channel Report ===")
print(f"Mismatch Gamma (50->150 Ohm)   : +{GAMMA:.2f} (1st echo = {GAMMA**2*100:.1f}% at +{ECHO_DELAY_UI} UI)")
print(f"S21 @ Nyquist (500 kHz) RC     : {to_db(S21_rc)[nyq_idx]:.2f} dB")
print(f"S21 @ Nyquist (500 kHz) Stage6 : {to_db(S21_stage6)[nyq_idx]:.2f} dB")
print(f"S21 @ Nyquist (500 kHz) +CTLE  : {to_db(S21_with_ctle)[nyq_idx]:.2f} dB")
print(f"Worst-Case S11 (Return Loss)   : {worst_s11_db:.2f} dB (good target is < -14 dB)")
print("\nPulse Response Cursors (after CTLE):")
for k, val in zip(cursor_ks, cursor_vals):
    tag = "  <-- MAIN" if k == 0 else ("  <-- 1st ECHO" if k == 3 else ("  <-- 2nd ECHO" if k == 6 else ""))
    print(f"  h[{k:+d}] = {val:+.4f}{tag}")
print(f"\nHalf-Eye Threshold Margin (h0) : {h0:.3f} V")
print(f"Worst-Case ISI (3 * sum|tail|) : {worst_isi_v:.3f} V  --> {'EYE CLOSED' if worst_isi_v >= h0 else 'Margin left'}")

# PRBS15 through channel + CTLE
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

def pam4_to_bits_scaled(samples, scale):
    """Ideal gain-normalized slicer (simulates AGC scaling thresholds to h[0])."""
    lvl = np.digitize(samples, [-2.0 * scale, 0.0, 2.0 * scale])
    out = np.empty(2 * len(samples), dtype=np.int8)
    out[0::2] = np.array([0, 0, 1, 1], dtype=np.int8)[lvl]
    out[1::2] = np.array([0, 1, 1, 0], dtype=np.int8)[lvl]
    return out

tx_bits = generate_prbs15(2 * N_SYM)
tx_syms = bits_to_pam4(tx_bits)
tx_wave = np.repeat(tx_syms, SPS)

rx_stage6 = apply_stage6_channel(tx_wave)
rx_ctle = signal.lfilter(b_ctle, a_ctle, rx_stage6)

# Align waveform so each symbol's main peak sits cleanly at 0.50 UI
rx_aligned = np.roll(rx_ctle, -(pulse_delay - SPS // 2))

GUARD = 40
sampled = rx_aligned[GUARD * SPS + SPS // 2 : (N_SYM - GUARD) * SPS + SPS // 2 : SPS]
rx_bits = pam4_to_bits_scaled(sampled, h0)
valid_bits = tx_bits[2 * GUARD : 2 * (N_SYM - GUARD)]
ber_ctle_only = np.mean(rx_bits != valid_bits)
print(f"BER (Stage 6 + CTLE only, 0 noise!): {ber_ctle_only:.3e}")

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
f_khz = freqs / 1e3

# S21 Insertion Loss
ax = axes[0, 0]
ax.plot(f_khz, to_db(S21_rc), "--", color="gray", linewidth=1.3, label="Stage 4 Simple RC")
ax.plot(f_khz, to_db(S21_stage6), color="#d62728", linewidth=1.5, label="Stage 6 (2-Pole + 3-UI Echo)")
ax.plot(f_khz, to_db(S21_with_ctle), color="#1f77b4", linewidth=1.6, label="Stage 6 + Stage 4 CTLE")
ax.axvline(500, color="green", linestyle=":", linewidth=1.2, label="Nyquist (500 kHz)")
ax.set_title("1. Insertion Loss |S21| (dB)\n(Echo Causes Periodic Notches)")
ax.set_xlabel("Frequency (kHz)")
ax.set_ylabel("|S21| (dB)")
ax.set_xlim(0, 1500)
ax.set_ylim(-28, 3)
ax.legend(fontsize=8, loc="lower left")
ax.grid(True, alpha=0.3)

# S11 Return Loss
ax = axes[0, 1]
ax.plot(f_khz, to_db(S11_refl), color="#ff7f0e", linewidth=1.5, label="Mismatch Segment |S11|")
ax.axhline(-14, color="green", linestyle="--", linewidth=1.1, label="Good Connector Ref (-14 dB)")
ax.axvline(500, color="gray", linestyle=":", linewidth=1.1, label="Nyquist (500 kHz)")
ax.set_title(f"2. Return Loss |S11| (dB)\n({Z0:.0f}Ω → {Z_MISMATCH:.0f}Ω → {Z0:.0f}Ω, Γ=+{GAMMA:.2f})")
ax.set_xlabel("Frequency (kHz)")
ax.set_ylabel("|S11| (dB)")
ax.set_xlim(0, 1500)
ax.set_ylim(-35, 2)
ax.legend(fontsize=8, loc="lower right")
ax.grid(True, alpha=0.3)

# Pulse Response & Cursors
ax = axes[1, 0]
t_ui = (np.arange(len(pulse_ctle)) - peak_idx) / SPS
ax.plot(t_ui, pulse_raw, "--", color="gray", alpha=0.65, linewidth=1.2, label="Before CTLE")
ax.plot(t_ui, pulse_ctle, color="#1f77b4", linewidth=1.6, label="After Stage 4 CTLE")
ax.stem(cursor_ks, cursor_vals, linefmt="r-", markerfmt="ro", basefmt="k-", label="Sampled Cursors h[k]")
ax.set_title("3. Single-Pulse Response (Cursors)\n(Look at Ghost Echoes at h[+3] & h[+6])")
ax.set_xlabel("Time Relative to Main Peak (UI)")
ax.set_ylabel("Amplitude (V per 1 V pulse)")
ax.set_xlim(-2.2, 8.2)
ax.set_ylim(-0.08, 0.85)
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3)

# Resulting PAM4 Eye (After CTLE, NO DFE yet)
ax = axes[1, 1]
t_eye = np.arange(2 * SPS) / SPS
for i in range(GUARD, GUARD + 300):
    ax.plot(t_eye, rx_aligned[i * SPS : (i + 2) * SPS], color="#d62728", alpha=0.14, linewidth=0.7)
for th in [-2 * h0, 0.0, 2 * h0]:
    ax.axhline(th, color="black", linestyle="--", linewidth=0.8, alpha=0.65)
ax.set_title(f"4. PAM4 Eye After CTLE Only (NO DFE)\nBER = {ber_ctle_only:.2e} — Even With Zero Noise")
ax.set_xlabel("Time (UI)")
ax.set_ylabel("Voltage (V)")
ax.set_xlim(0, 2.0)
ax.set_ylim(-3.2, 3.2)
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("channel_reflections.png", dpi=180)
print("Saved plot to channel_reflections.png")
plt.show()