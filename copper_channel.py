import numpy as np
import matplotlib.pyplot as plt

num_symbols = 12
sps = 16 

np.random.seed(42)
indices = np.random.randint(0, 4, size=num_symbols)
levels = np.array([-3, -1, 1, 3])
symbols = levels[indices]
clean_wave = np.repeat(symbols, sps)

#Build the copper wire "echo fingerprint" (Impulse Response)
#tau = how sluggish the wire is, measured in time slices (0.8 symbols long)
tau = 0.8 * sps
t = np.arange(0, 6 * sps)  #Timeline for the echo tail (6 symbols long)

h = np.exp(-t / tau)    
h = h / np.sum(h)          

#Pass the clean signal through the wire (Convolution)
#[:len(clean_wave)] trims off the leftover tail at the very end so both waves line up
smeared_wave = np.convolve(clean_wave, h)[:len(clean_wave)]

#Add random thermal static (AWGN)
noise_level = 0.25  #Average strength (standard deviation) of the random wiggles
noise = np.random.normal(0, noise_level, size=len(smeared_wave))
received_wave = smeared_wave + noise

plt.figure(figsize=(11, 5))
plt.plot(clean_wave, label="1. Clean TX Signal", linestyle="--", color="gray", alpha=0.8)
plt.plot(smeared_wave, label="2. After Wire Blur (ISI)", linewidth=2, color="blue")
plt.plot(received_wave, label="3. Wire Blur + Thermal Noise", linewidth=1.2, color="red", alpha=0.75)

plt.yticks([-3, -1, 1, 3])
plt.xlabel("Time (sample slices)")
plt.ylabel("Voltage Level")
plt.title("What a Blurry Copper Wire + Noise Does to PAM4")
plt.legend()
plt.grid(True)

plt.savefig("copper_channel.png")
print("Saved graph to copper_channel.png")
plt.show()